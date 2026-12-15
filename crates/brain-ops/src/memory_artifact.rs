//! Durable per-memory write-artifact bundle.
//!
//! A memory's write produces derived artifacts across several stages — the
//! embedding vector (sync), the stored metadata row (sync), the typed-graph
//! rows (async extractor), the derived `SimilarTo` / `FollowedBy` edges
//! (async auto_edge / temporal_edge), and the analyzed lexical terms (async
//! text-indexer). Only the vector's *embedding* and the graph/edge *rows*
//! survive in their native tables; the analyzed terms are otherwise discarded
//! once indexed. This module keeps a friendly, denormalized copy of that set
//! in one redb table (`MEMORY_ARTIFACTS`, value = JSON of
//! [`EncodeStageArtifact`]) so `MEMORY_INSPECT` can show any memory's full
//! write story later, not just the one just written via the live ENCODE trace.
//!
//! ## The embedding is not in the bundle
//!
//! The bundle omits the embedding. Its vector lives in the space's sealed frames;
//! a metadata pointer selects its row. Inspect hydrates the vector from that frame.
//! Key destruction makes the frame unreadable; sealed bytes remain until compaction.
//!
//! ## Incremental population, no lost update
//!
//! The bundle is built up by several producers at different times:
//! - **sync** (apply, on the ack txn): the record + analyzed terms,
//!   piggybacked on the memory-row write so it costs no extra transaction on
//!   the ack path.
//! - **async** (background workers, off the ack path): the extractor merges
//!   the graph, `auto_edge` / `temporal_edge` merge the derived edges.
//!
//! Every async producer uses [`merge_memory_artifact`] — a read-modify-write
//! inside a single redb write txn. redb's exclusive write lock serializes
//! concurrent producers on the shard, so a later merge never clobbers an
//! earlier one's fields; each touches only its own portion of the bundle. The
//! extractor and the two edge workers additionally share one field (`graph`)
//! rather than each getting their own — see [`merge_edge_links`] for how they
//! avoid clobbering each other there. The sync producer is the exception: it
//! writes the row outright, because it runs under a freshly reserved memory id
//! where no bundle can exist yet (see [`put_sync_artifact`]).

use brain_core::nodes::assertion_derivation::{
    AssertionId, AssertionSetRows, MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS,
    MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::relation::RelationQualification;
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::SourceContext;
use brain_core::nodes::{
    AssertionKind, Citation, CreatedAt, Modality, PredicateResolution, StructuralSlot,
};
use brain_core::MemoryId;
use brain_metadata::tables::lexical_postings::{
    lexical_key, LexicalPostingsError, PostingsReader, LEXICAL_FORWARD_TABLE,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::memory_payload::{self, MemoryKeying};
use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
use brain_metadata::tables::relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE};
use brain_metadata::tables::statement::{
    STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_PREDICATE_ID_TABLE,
};
use brain_metadata::{
    AssertionProjection, DerivedDocumentPath, DerivedSearchDocument, EventLookup, EventPosting,
    EventPostingStart, EventPostingTime, EventProjection, MetadataDb, OccurrenceProjection,
    RowScope, SpaceAssertionTable, SubjectDataKeys, TextReader,
};
use brain_planner::executor::{TraceBudget, TraceLimits};
use brain_protocol::envelope::response::{
    EncodeGraphEdge, EncodeGraphNode, EncodeStageArtifact, EncodeStageGraph,
    EncodeStageKeywordField, EncodeStageRecord,
};
use brain_protocol::ops::assertion_read::{
    AssertionInspectRow, AssertionInspectView, AssertionTimeAnchorView, CreatedAtView,
    InspectCollection, InspectCursor, PromotedAssertionView, PromotedTimeView,
};
use brain_protocol::ops::memory::{
    trace_encoded_len, InspectMention, InspectNeighbour, InspectNeighbourDirection,
    InspectOccurrence, InspectOccurrenceKind, InspectOccurrenceRole, InspectPostingKey,
    InspectPostingMembership, InspectProjection, InspectReaderIndex, InspectReaderParity,
    InspectReaderState, InspectRelationshipDocument, InspectSieve, InspectSieveReason,
    MemoryInspectDiagnostics, TraceCitation, TraceOccurrenceId, TracePostingField,
    TraceReadBackend, TraceSection, TraceSpan, TRACE_MAX_ENCODED_BYTES, TRACE_MAX_LABEL_BYTES,
    TRACE_MAX_ROW_WITNESSES, TRACE_MAX_SECTION_ROWS,
};
use brain_protocol::ops::relation::typed_relation_qualification;
use brain_storage::wal::payload::{AssertionSetCodecLimits, MAX_DERIVATION_RECORD_BYTES};
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableMultimapTable, ReadableTable, WriteTransaction};

use crate::apply::{RedbFault, StorageFault};
use crate::error::OpError;

pub fn inspect_live_row(
    txn: &ReadTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<Option<MemoryMetadata>, OpError> {
    if id.namespace() != scope.namespace() {
        return Ok(None);
    }
    let memories = txn.open_table(MEMORIES_TABLE).map_err(inspect_storage)?;
    let row = memories.get(id.to_be_bytes()).map_err(inspect_storage)?;
    Ok(row.map(|row| row.value()).filter(|row| {
        row.memory_id() == id && scope.owns(row.namespace_id, row.space_id_bytes) && row.is_active()
    }))
}

fn inspect_storage(error: impl std::fmt::Display) -> OpError {
    OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}

fn citation(span: EvidenceSpan) -> TraceCitation {
    TraceCitation {
        memory_id: span.memory_id().raw(),
        span: TraceSpan::new(span.start(), span.end()).expect("checked evidence span"),
    }
}

fn whole_source(id: MemoryId, text: &str) -> Option<TraceCitation> {
    let end = u32::try_from(text.len()).ok()?;
    EvidenceSpan::new(id, text, 0, end).ok().map(citation)
}

mod inspect_paging;

use inspect_paging::InspectPublication;
pub use inspect_paging::{InspectPageLimit, InspectPageRequest};

pub struct InspectArtifactSource<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
    identity: SpaceIdentity,
    keys: &'a dyn SubjectDataKeys,
    row: &'a MemoryMetadata,
    text: &'a str,
}

pub struct InspectArtifactProjection {
    pub source_context: Option<SourceContext>,
    pub assertion_inspect: Option<AssertionInspectView>,
    pub diagnostics: MemoryInspectDiagnostics,
}

impl<'a> InspectArtifactSource<'a> {
    pub fn new(
        txn: &'a ReadTransaction,
        scope: RowScope,
        identity: SpaceIdentity,
        keys: &'a dyn SubjectDataKeys,
        row: &'a MemoryMetadata,
        text: &'a str,
    ) -> Self {
        Self {
            txn,
            scope,
            identity,
            keys,
            row,
            text,
        }
    }

    pub fn project(
        &self,
        artifact: &mut EncodeStageArtifact,
        lexical: Option<&dyn brain_index::LexicalRetriever>,
        page: InspectPageRequest,
    ) -> Result<InspectArtifactProjection, OpError> {
        use InspectProjection::*;
        use InspectSieveReason::*;

        let source_context = self
            .row
            .open_source_context(Some(self.keys), self.text)
            .map_err(inspect_storage)?;
        let created_at = source_context.as_ref().and_then(SourceContext::created_at);
        if let Some(record) = &mut artifact.record {
            record.created_at = created_at.map(Into::into);
            record.ingested_at = self.row.ingested_at;
        }

        let pager = page.bind(self.scope, self.identity, self.row.memory_id())?;
        let table = SpaceAssertionTable::new(
            self.identity,
            self.scope.namespace(),
            self.keys,
            AssertionSetCodecLimits {
                max_assertions: MAX_DERIVATION_CANDIDATES,
                max_receipt_rows: 2 * MAX_DETECTED_SPANS
                    + 2 * MAX_DERIVATION_CANDIDATES
                    + MAX_SLOT_DOWNGRADES,
                max_bytes: MAX_DERIVATION_RECORD_BYTES,
            },
        );
        let active = table
            .read(
                self.txn,
                self.row.memory_id(),
                self.row.subject(),
                self.text,
            )
            .map_err(inspect_storage)?;
        let failed = if active.is_none() {
            brain_metadata::read_failed_derivation(
                self.txn,
                self.identity,
                self.scope,
                self.row,
                self.keys,
            )
            .map_err(inspect_storage)?
        } else {
            None
        };
        let settlement = match (&active, &failed) {
            (Some((lsn, set)), _) => Some((
                InspectPublication::Active(*lsn, set.key().generation()),
                set.schema_generation_id(),
                set.receipt(),
            )),
            (None, Some(failed)) => Some((
                InspectPublication::Failed(failed.publication(), failed.generation()),
                failed.schema_generation(),
                failed.receipt(),
            )),
            (None, None) => None,
        };
        let assertion_inspect = if let Some((publication, schema, receipt)) = settlement {
            let mut pages = pager.open(self.row.encoded_at_lsn, publication, schema)?;
            let receipt = brain_metadata::project_receipt(schema, receipt, &mut pages)?;
            let allowance = InspectSample::assertion_row_allowance(&receipt);
            let assertions = if let Some((_, set)) = &active {
                pages.page(
                    InspectCollection::Assertions,
                    set.rows().map(AssertionInspectRow::from),
                    allowance,
                )?
            } else {
                pages.page(InspectCollection::Assertions, std::iter::empty(), allowance)?
            };
            pages.finish()?;
            Some(AssertionInspectView {
                assertions,
                receipt: Some(receipt),
            })
        } else {
            pager.check_unpublished()?;
            None
        };
        let mut sample = InspectSample::new(assertion_inspect.as_ref());
        if assertion_inspect.is_none() {
            sample.omit(Receipt, Unavailable, 1);
        }

        let mut occurrences = TraceSection::default();
        let mut relationships = TraceSection::default();
        self.documents(
            &mut sample,
            &mut occurrences,
            &mut relationships,
            created_at,
            active.as_ref().map(|(_, set)| set),
        )?;
        let (mut posting_membership, indexed_terms, native_state) =
            self.postings(&mut sample, source_context.as_ref())?;
        self.fact_memberships(&mut sample, &mut posting_membership)?;
        let neighbours = self.neighbours(&mut sample)?;
        let reader_parity = self.reader_parity(native_state, lexical, &mut sample)?;
        artifact.keyword_fields = if indexed_terms.is_empty() {
            Vec::new()
        } else {
            vec![EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: indexed_terms,
            }]
        };

        let diagnostics = MemoryInspectDiagnostics {
            derivation_timing: None,
            occurrences: (occurrences.observed != 0).then_some(occurrences),
            relationships: (relationships.observed != 0).then_some(relationships),
            posting_membership: Some(posting_membership),
            reader_parity: Some(reader_parity),
            neighbours: Some(neighbours),
            sieve: Some(TraceSection {
                observed: sample.omissions.len() as u64,
                rows: sample.omissions,
                truncated: false,
            }),
        };
        Ok(InspectArtifactProjection {
            source_context,
            assertion_inspect,
            diagnostics,
        })
    }

    fn documents(
        &self,
        sample: &mut InspectSample,
        occurrences: &mut TraceSection<InspectOccurrence>,
        relationships: &mut TraceSection<InspectRelationshipDocument>,
        created_at: Option<&CreatedAt>,
        assertions: Option<&AssertionSetRows>,
    ) -> Result<(), OpError> {
        use InspectProjection::*;
        use InspectSieveReason::*;

        let id = self.row.memory_id();
        let (documents, truncated) = brain_metadata::bounded_source_documents(
            self.txn,
            self.scope,
            id,
            brain_metadata::MAX_OCCURRENCE_LOOKUP,
        )
        .map_err(inspect_storage)?;
        if truncated {
            sample.omit(InspectProjection::Relationships, WorkLimit, 1);
            sample.omit(InspectProjection::Occurrences, WorkLimit, 1);
        }
        if documents.is_empty() {
            return Ok(());
        }
        let events = brain_metadata::event_postings(
            self.txn,
            &EventLookup::Source(id),
            EventProjection::Event,
            None,
            EventPostingStart::First,
            brain_metadata::MAX_OCCURRENCE_LOOKUP,
        )
        .map_err(inspect_storage)?;
        let seeds =
            brain_metadata::occurrence_seeds(self.txn, id, brain_metadata::MAX_OCCURRENCE_RECORDS)
                .map_err(inspect_storage)?;
        for document_id in documents {
            let Some(document) = brain_metadata::read_derived_search_document(
                self.txn,
                self.identity,
                self.scope,
                id,
                document_id,
                self.row.subject(),
                self.keys,
            )
            .map_err(inspect_storage)?
            else {
                sample.omit(Receipt, NotLive, 1);
                continue;
            };
            let span = document.span().in_memory(id, self.text).map(citation);
            match document.path() {
                DerivedDocumentPath::Relationship { relation } => {
                    sample.record(
                        Relationships,
                        relationships,
                        self.relationship(&document, relation, span, assertions)?,
                    );
                }
                DerivedDocumentPath::Occurrence { event } => {
                    let proof = event.zip(span).and_then(|(event, citation)| {
                        events.postings.iter().find(|posting| {
                            posting.event_id() == event
                                && document.facts().contains(&posting.fact_id())
                                && posting.witness().start() == citation.span.start()
                                && posting.witness().end() == citation.span.end()
                        })
                    });
                    let assertion = AssertionProjection::Document(document.id())
                        .time_for_source(self.txn, id, |_| true)
                        .map_err(inspect_storage)?;
                    if let (Some(assertion), Some(span)) = (assertion, span) {
                        let row = if event.is_some() && proof.is_none() {
                            Err(if events.complete { NotLive } else { WorkLimit })
                        } else {
                            self.assertion_occurrence(
                                assertions, assertion, span, proof, created_at, sample,
                            )?
                        };
                        sample.record(Occurrences, occurrences, row);
                        continue;
                    }
                    let seed = seeds.iter().find(|seed| seed.evidence == document.span());
                    let row = match (seed, proof, span) {
                        (_, _, None) => Err(MissingCitation),
                        (Some(seed), Some(proof), Some(span)) => {
                            self.occurrence(seed, Some(proof), span, created_at, sample)?
                        }
                        (Some(seed), None, Some(span)) if event.is_none() => {
                            self.occurrence(seed, None, span, created_at, sample)?
                        }
                        (_, None, _) if !events.complete => Err(WorkLimit),
                        (_, None, _) if event.is_some() => Err(NotLive),
                        _ => Err(Unresolved),
                    };
                    sample.record(Occurrences, occurrences, row);
                }
                DerivedDocumentPath::GeneratedQuestion => {}
            }
        }
        Ok(())
    }

    fn assertion_occurrence(
        &self,
        assertions: Option<&AssertionSetRows>,
        projection: (AssertionId, EventPostingTime),
        citation: TraceCitation,
        proof: Option<&EventPosting>,
        created_at: Option<&CreatedAt>,
        sample: &mut InspectSample,
    ) -> Result<Result<InspectOccurrence, InspectSieveReason>, OpError> {
        let (id, time) = projection;
        let Some(set) = assertions.filter(|set| {
            set.key() == id.key() && set.source_revision() == self.row.encoded_at_lsn
        }) else {
            return Ok(Err(InspectSieveReason::NotLive));
        };
        let Ok(index) = set
            .assertions()
            .binary_search_by_key(&id.ordinal(), |row| row.id())
        else {
            return Ok(Err(InspectSieveReason::NotLive));
        };
        let assertion = &set.assertions()[index];
        if assertion.nested()
            || assertion.span().start() != citation.span.start()
            || assertion.span().end() != citation.span.end()
        {
            return Ok(Err(InspectSieveReason::MissingCitation));
        }
        if let Some(proof) = proof {
            if let Some(reason) = self.occurrence_proof_refusal(proof, citation)? {
                return Ok(Err(reason));
            }
        }
        let local_id = u16::try_from(index + 1).map_err(inspect_storage)?;
        let mut mentions = TraceSection::default();
        for witness in OccurrenceProjection::new(assertion).witnesses() {
            let Citation::Span(span) = witness.citation else {
                continue;
            };
            let role = match witness.slot {
                Some(StructuralSlot::Subject) => InspectOccurrenceRole::Actor,
                Some(StructuralSlot::Object) => InspectOccurrenceRole::Patient,
                Some(StructuralSlot::Recipient) => InspectOccurrenceRole::Recipient,
                Some(StructuralSlot::Origin) => InspectOccurrenceRole::Origin,
                Some(StructuralSlot::Destination) => InspectOccurrenceRole::Destination,
                Some(StructuralSlot::Location) => InspectOccurrenceRole::Place,
                None => InspectOccurrenceRole::Reporter,
                _ => InspectOccurrenceRole::Participant,
            };
            let mention = if mentions.rows.len() < TRACE_MAX_ROW_WITNESSES {
                Ok(InspectMention {
                    entity_id: witness.entity.to_bytes(),
                    role,
                    span: TraceSpan::new(span.start(), span.end()).map_err(inspect_storage)?,
                    extractor_id: None,
                })
            } else {
                Err(InspectSieveReason::RowLimit)
            };
            sample.record(InspectProjection::Occurrences, &mut mentions, mention);
        }
        let kind = match (assertion.kind(), assertion.modality()) {
            (_, Modality::Intended | Modality::Scheduled) => InspectOccurrenceKind::Plan,
            (AssertionKind::Event, _) => InspectOccurrenceKind::Occurrence,
            (AssertionKind::State, _) => InspectOccurrenceKind::State,
        };
        let predicate_id =
            assertion
                .predicate()
                .and_then(|predicate| match predicate.resolution() {
                    PredicateResolution::Declared(id) => Some(id.raw()),
                    PredicateResolution::Open => None,
                });
        Ok(Ok(InspectOccurrence {
            citation,
            local_id,
            canonical_id: TraceOccurrenceId {
                memory_id: id.memory_id().raw(),
                local_id,
            },
            event_id: proof.map(|posting| posting.event_id().to_bytes()),
            kind,
            predicate_id,
            created_at: created_at.map(Into::into),
            promoted_assertion: Some(project_promoted_assertion(id, time, Some(self.text))?),
            mentions: (mentions.observed != 0).then_some(mentions),
        }))
    }

    fn relationship(
        &self,
        document: &DerivedSearchDocument,
        relation: brain_core::RelationId,
        span: Option<TraceCitation>,
        assertions: Option<&AssertionSetRows>,
    ) -> Result<Result<InspectRelationshipDocument, InspectSieveReason>, OpError> {
        let Some(citation) = span else {
            return Ok(Err(InspectSieveReason::MissingCitation));
        };
        let relations = self
            .txn
            .open_table(RELATION_METADATA_TABLE)
            .map_err(inspect_storage)?;
        let Some(row) = relations
            .get(relation.to_bytes())
            .map_err(inspect_storage)?
        else {
            return Ok(Err(InspectSieveReason::NotLive));
        };
        let row = row.value();
        if row.scope() != self.scope {
            return Ok(Err(InspectSieveReason::NotVisible));
        }
        if !row.is_current() || row.is_tombstoned() {
            return Ok(Err(InspectSieveReason::NotLive));
        }
        let evidence = self
            .txn
            .open_table(RELATION_BY_EVIDENCE_TABLE)
            .map_err(inspect_storage)?;
        if evidence
            .get((
                self.scope.namespace_id,
                self.scope.space_id_bytes,
                self.row.memory_id_bytes,
                relation.to_bytes(),
            ))
            .map_err(inspect_storage)?
            .is_none()
        {
            return Ok(Err(InspectSieveReason::MissingCitation));
        }
        let Some((subject, object)) = row.entity_endpoints() else {
            return Ok(Err(InspectSieveReason::Unresolved));
        };
        let posting = AssertionProjection::Document(document.id())
            .time_for_source(self.txn, self.row.memory_id(), |_| true)
            .map_err(inspect_storage)?;
        let (qualification, promoted_assertion) = if let Some((id, time)) = posting {
            let Some(set) = assertions.filter(|set| {
                set.key() == id.key() && set.source_revision() == self.row.encoded_at_lsn
            }) else {
                return Ok(Err(InspectSieveReason::NotLive));
            };
            let Ok(index) = set
                .assertions()
                .binary_search_by_key(&id.ordinal(), |row| row.id())
            else {
                return Ok(Err(InspectSieveReason::NotLive));
            };
            let assertion = &set.assertions()[index];
            (
                RelationQualification {
                    polarity: assertion.polarity(),
                    modality: assertion.modality(),
                    recurrence: assertion.recurrence(),
                },
                Some(project_promoted_assertion(id, time, Some(self.text))?),
            )
        } else {
            (
                typed_relation_qualification(row.polarity(), row.modality()),
                None,
            )
        };
        Ok(Ok(InspectRelationshipDocument {
            document_id: document.id().to_bytes(),
            citation,
            subject_id: subject.to_bytes(),
            predicate_id: row.relation_type_id,
            object_id: object.to_bytes(),
            polarity: qualification.polarity,
            modality: qualification.modality,
            recurrence: qualification.recurrence,
            promoted_assertion,
        }))
    }

    fn occurrence(
        &self,
        seed: &brain_metadata::OccurrenceSeed,
        proof: Option<&EventPosting>,
        citation: TraceCitation,
        created_at: Option<&CreatedAt>,
        sample: &mut InspectSample,
    ) -> Result<Result<InspectOccurrence, InspectSieveReason>, OpError> {
        use brain_metadata::{OccurrenceKind, OccurrenceRole};
        use InspectSieveReason::*;

        let source = self.row.memory_id();
        if seed.canonical.source != source {
            let Some(canonical) = inspect_live_row(self.txn, self.scope, seed.canonical.source)?
            else {
                return Ok(Err(NotLive));
            };
            if canonical.subject() != self.row.subject() {
                return Ok(Err(NotVisible));
            }
            let text = brain_metadata::TextReader::open(self.txn, Some(self.keys), self.scope)
                .and_then(|reader| reader.get_string_of_row(&canonical))
                .map_err(inspect_storage)?;
            let seeds = brain_metadata::occurrence_seeds(
                self.txn,
                seed.canonical.source,
                brain_metadata::MAX_OCCURRENCE_RECORDS,
            )
            .map_err(inspect_storage)?;
            if !seeds.iter().any(|prior| {
                prior.local_id == seed.canonical.local_id
                    && text.as_deref().is_some_and(|text| {
                        prior
                            .evidence
                            .in_memory(seed.canonical.source, text)
                            .is_some()
                    })
            }) {
                return Ok(Err(MissingCitation));
            }
        }
        let mut mentions = TraceSection::default();
        for cited in &seed.roles {
            let Some(span) = cited.span.in_memory(source, self.text) else {
                sample.omit(InspectProjection::Occurrences, MissingCitation, 1);
                continue;
            };
            let role = match cited.role {
                OccurrenceRole::Actor => InspectOccurrenceRole::Actor,
                OccurrenceRole::Participant => InspectOccurrenceRole::Participant,
                OccurrenceRole::Experiencer => InspectOccurrenceRole::Experiencer,
                OccurrenceRole::Recipient => InspectOccurrenceRole::Recipient,
                OccurrenceRole::Patient => InspectOccurrenceRole::Patient,
                OccurrenceRole::Theme => InspectOccurrenceRole::Theme,
                OccurrenceRole::Origin => InspectOccurrenceRole::Origin,
                OccurrenceRole::Destination => InspectOccurrenceRole::Destination,
                OccurrenceRole::Beneficiary => InspectOccurrenceRole::Beneficiary,
                OccurrenceRole::Instrument => InspectOccurrenceRole::Instrument,
                OccurrenceRole::Place => InspectOccurrenceRole::Place,
                OccurrenceRole::Occasion => InspectOccurrenceRole::Occasion,
            };
            let mention = if mentions.rows.len() < TRACE_MAX_ROW_WITNESSES {
                Ok(InspectMention {
                    entity_id: cited.entity.to_bytes(),
                    role,
                    span: crate::memory_artifact::citation(span).span,
                    extractor_id: None,
                })
            } else {
                Err(RowLimit)
            };
            sample.record(InspectProjection::Occurrences, &mut mentions, mention);
        }
        let mut event_time = None;
        let mut predicate_id = None;
        if let Some(proof) = proof {
            if let Some(reason) = self.occurrence_proof_refusal(proof, citation)? {
                return Ok(Err(reason));
            }
            predicate_id = Some(proof.predicate().raw());
            event_time = self.occurrence_time(proof)?;
        }
        Ok(Ok(InspectOccurrence {
            citation,
            local_id: seed.local_id,
            canonical_id: TraceOccurrenceId {
                memory_id: seed.canonical.source.raw(),
                local_id: seed.canonical.local_id,
            },
            event_id: proof.map(|proof| proof.event_id().to_bytes()),
            kind: match seed.kind {
                OccurrenceKind::Occurrence => InspectOccurrenceKind::Occurrence,
                OccurrenceKind::State => InspectOccurrenceKind::State,
                OccurrenceKind::Preference => InspectOccurrenceKind::Preference,
                OccurrenceKind::Plan => InspectOccurrenceKind::Plan,
                OccurrenceKind::Attribute => InspectOccurrenceKind::Attribute,
            },
            predicate_id,
            created_at: created_at.map(Into::into),
            promoted_assertion: event_time,
            mentions: (mentions.observed != 0).then_some(mentions),
        }))
    }

    fn occurrence_proof_refusal(
        &self,
        proof: &EventPosting,
        citation: TraceCitation,
    ) -> Result<Option<InspectSieveReason>, OpError> {
        let facts =
            brain_metadata::space_stats::statement_snapshot(self.txn).map_err(inspect_storage)?;
        let Some(fact) = facts
            .get(proof.fact_id().to_bytes())
            .map_err(inspect_storage)?
        else {
            return Ok(Some(InspectSieveReason::NotLive));
        };
        let fact = fact.value();
        if fact.scope() != self.scope || !fact.is_readable() {
            return Ok(Some(InspectSieveReason::NotLive));
        }
        let cited = fact.canonical_citations().any(|span| {
            span.memory_id() == self.row.memory_id()
                && span.start() == citation.span.start()
                && span.end() == citation.span.end()
        });
        Ok((!cited).then_some(InspectSieveReason::MissingCitation))
    }

    fn occurrence_time(
        &self,
        proof: &EventPosting,
    ) -> Result<Option<PromotedAssertionView>, OpError> {
        let Some(time) = proof.assertion_time() else {
            return Ok(None);
        };
        let id = time
            .assertion_id(self.row.memory_id())
            .map_err(inspect_storage)?;
        project_promoted_assertion(id, time, Some(self.text)).map(Some)
    }

    fn neighbours(
        &self,
        sample: &mut InspectSample,
    ) -> Result<TraceSection<InspectNeighbour>, OpError> {
        let mut neighbours = TraceSection::default();
        let reader =
            TextReader::open(self.txn, Some(self.keys), self.scope).map_err(inspect_storage)?;
        for (id, direction) in self.row.exchange_neighbours().into_iter().zip([
            InspectNeighbourDirection::Previous,
            InspectNeighbourDirection::Next,
        ]) {
            let Some(id) = id else { continue };
            let row = match inspect_live_row(self.txn, self.scope, id)? {
                Some(row)
                    if row.session() == self.row.session()
                        && row.subject() == self.row.subject() =>
                {
                    let text = reader.get_string_of_row(&row).map_err(inspect_storage)?;
                    text.as_deref()
                        .and_then(|text| whole_source(id, text))
                        .map(|citation| InspectNeighbour {
                            direction,
                            session_id: row.session_id,
                            citation,
                        })
                        .ok_or(InspectSieveReason::MissingCitation)
                }
                Some(_) => Err(InspectSieveReason::NotVisible),
                None => Err(InspectSieveReason::NotLive),
            };
            sample.record(InspectProjection::Neighbours, &mut neighbours, row);
        }
        Ok(neighbours)
    }

    fn fact_memberships(
        &self,
        sample: &mut InspectSample,
        rows: &mut TraceSection<InspectPostingMembership>,
    ) -> Result<(), OpError> {
        const MAX_FACT_PROBES: usize = 2 * TRACE_MAX_SECTION_ROWS;
        use InspectSieveReason::*;

        let projection = InspectProjection::PostingMembership;
        let index = match self.txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(()),
            Err(error) => return Err(inspect_storage(error)),
        };
        let facts =
            brain_metadata::space_stats::statement_snapshot(self.txn).map_err(inspect_storage)?;
        let predicates = self
            .txn
            .open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)
            .map_err(inspect_storage)?;
        let ns = self.scope.namespace_id;
        let space = self.scope.space_id_bytes;
        let id = self.row.memory_id();
        let key = |fact| (ns, space, id.to_be_bytes(), fact);
        let entries = index
            .range(key([0; 16])..=key([u8::MAX; 16]))
            .map_err(inspect_storage)?;
        for (probe, entry) in entries.enumerate() {
            if probe == MAX_FACT_PROBES {
                rows.truncated = true;
                sample.omit(projection, WorkLimit, 1);
                break;
            }
            let (key, _) = entry.map_err(inspect_storage)?;
            let (_, _, _, fact_id) = key.value();
            let Some(fact) = facts.get(fact_id).map_err(inspect_storage)? else {
                sample.record(projection, rows, Err(NotLive));
                continue;
            };
            let fact = fact.value();
            let row = if !self.scope.owns(fact.namespace_id, fact.space_id_bytes) {
                Err(NotVisible)
            } else if !brain_metadata::statement::has_no_withdrawal(&fact) {
                Err(NotLive)
            } else if let Some(citation) = fact
                .canonical_citations()
                .filter(|span| span.memory_id() == id)
                .find_map(|span| EvidenceSpan::new(id, self.text, span.start(), span.end()).ok())
                .map(citation)
            {
                let present = predicates
                    .get((ns, space, fact.predicate_id, fact_id))
                    .map_err(inspect_storage)?
                    .is_some();
                Ok(InspectPostingMembership {
                    backend: TraceReadBackend::Records,
                    key: InspectPostingKey::Predicate {
                        predicate_id: fact.predicate_id,
                    },
                    citation,
                    present,
                    term_frequency: None,
                })
            } else {
                Err(MissingCitation)
            };
            sample.record(projection, rows, row);
        }
        Ok(())
    }

    fn postings(
        &self,
        sample: &mut InspectSample,
        source_context: Option<&SourceContext>,
    ) -> Result<
        (
            TraceSection<InspectPostingMembership>,
            Vec<String>,
            InspectReaderState,
        ),
        OpError,
    > {
        const MAX_POSTING_VISITS: usize = 512;
        const MAX_ANALYZED_BYTES: usize = 16 * 1024;
        let projection = InspectProjection::PostingMembership;
        let mut rows = TraceSection::default();
        let mut indexed_terms = Vec::new();
        let id = self.row.memory_id();
        let key = match lexical_key(
            self.txn,
            Some(self.keys),
            self.scope.namespace_id,
            self.scope.space(),
        ) {
            Ok(key) => key,
            Err(LexicalPostingsError::KeyAbsent) => {
                sample.omit(projection, InspectSieveReason::Unavailable, 1);
                rows.truncated = true;
                return Ok((rows, indexed_terms, InspectReaderState::Unavailable));
            }
            Err(error) => return Err(inspect_storage(error)),
        };
        let reader = PostingsReader::open(self.txn).map_err(inspect_storage)?;
        let corpus = reader.corpus(self.txn).map_err(inspect_storage)?;
        let state = if corpus
            .indexed_length(id)
            .map_err(inspect_storage)?
            .is_some()
        {
            InspectReaderState::Visible
        } else {
            InspectReaderState::Missing
        };
        let Some(citation) = whole_source(id, self.text) else {
            sample.omit(projection, InspectSieveReason::MissingCitation, 1);
            rows.truncated = true;
            return Ok((rows, indexed_terms, state));
        };
        let table = self
            .txn
            .open_multimap_table(LEXICAL_FORWARD_TABLE)
            .map_err(inspect_storage)?;
        let mut forward = table.get(id.to_be_bytes()).map_err(inspect_storage)?;
        let mut memberships = std::collections::HashMap::new();
        for entry in forward.by_ref().take(MAX_POSTING_VISITS) {
            let (digest, frequency) = entry.map_err(inspect_storage)?.value();
            memberships.insert(digest, frequency);
        }
        let complete = forward.is_empty();
        if !complete {
            rows.truncated = true;
            sample.omit(projection, InspectSieveReason::WorkLimit, forward.len());
        }

        let frequency = |digest: &[u8; 32]| match memberships.get(digest).copied() {
            Some(count) => Ok(Some(count)),
            None if complete => Ok(None),
            None => Err(InspectSieveReason::WorkLimit),
        };
        if let Some(creator) = source_context.and_then(SourceContext::creator) {
            let digest = key.speaker_digest(creator.name());
            let row = frequency(digest.as_bytes()).map(|count| InspectPostingMembership {
                backend: TraceReadBackend::NativePostings,
                key: InspectPostingKey::Speaker,
                citation,
                present: count == Some(0),
                term_frequency: None,
            });
            sample.record(projection, &mut rows, row);
        }

        let analyzed = if self.text.len() <= MAX_ANALYZED_BYTES {
            self.text
        } else {
            rows.truncated = true;
            sample.omit(projection, InspectSieveReason::WorkLimit, 1);
            let prefix = &self.text[..self.text.floor_char_boundary(MAX_ANALYZED_BYTES)];
            prefix
                .rsplit_once(char::is_whitespace)
                .map_or("", |(complete, _)| complete)
        };
        let mut terms = brain_index::lexical_terms(analyzed);
        terms.sort_unstable();
        terms.dedup();
        for term in terms {
            let count = frequency(key.digest(&term).as_bytes());
            let row = if term.len() > TRACE_MAX_LABEL_BYTES {
                Err(InspectSieveReason::ByteLimit)
            } else {
                count.map(|count| InspectPostingMembership {
                    backend: TraceReadBackend::NativePostings,
                    key: InspectPostingKey::Term {
                        field: TracePostingField::Keyword,
                        label: term,
                    },
                    citation,
                    present: count.is_some(),
                    term_frequency: count,
                })
            };
            if let Some(InspectPostingMembership {
                key: InspectPostingKey::Term { label, .. },
                present: true,
                ..
            }) = sample.record(projection, &mut rows, row)
            {
                indexed_terms.push(label.clone());
            }
        }
        Ok((rows, indexed_terms, state))
    }

    fn reader_parity(
        &self,
        native_state: InspectReaderState,
        lexical: Option<&dyn brain_index::LexicalRetriever>,
        sample: &mut InspectSample,
    ) -> Result<TraceSection<InspectReaderParity>, OpError> {
        let table = self
            .txn
            .open_table(NEXT_LSN_TABLE)
            .map_err(inspect_storage)?;
        let frontier = table
            .get(())
            .map_err(inspect_storage)?
            .map_or(0, |lsn| lsn.value().saturating_sub(1));
        let generation = *self.identity.generation().as_bytes();
        let mut rows = TraceSection::default();
        let projection = InspectProjection::ReaderParity;
        use brain_index::{LexicalGenerationIdentity, LexicalScope, SpaceAddress};

        let identity = LexicalGenerationIdentity::new(
            *self.identity.namespace().as_bytes(),
            *self.identity.space().0.as_bytes(),
            generation,
        )
        .map_err(inspect_storage)?;
        let address = SpaceAddress::new(self.scope.namespace(), self.identity.space());
        for (backend, index, state) in [
            (
                TraceReadBackend::Records,
                InspectReaderIndex::MemoryText,
                InspectReaderState::Visible,
            ),
            (
                TraceReadBackend::NativePostings,
                InspectReaderIndex::MemoryText,
                native_state,
            ),
        ] {
            let pinned = state != InspectReaderState::Unavailable;
            sample.record(
                projection,
                &mut rows,
                Ok(InspectReaderParity {
                    backend,
                    index,
                    state,
                    generation_id: generation,
                    records_frontier: frontier,
                    reader_generation_id: pinned.then_some(generation),
                    reader_frontier: pinned.then_some(frontier),
                }),
            );
        }
        for (scope, index) in [
            (LexicalScope::MemoryText, InspectReaderIndex::MemoryText),
            (
                LexicalScope::StatementText,
                InspectReaderIndex::StatementText,
            ),
        ] {
            let observed = lexical.and_then(|reader| {
                reader
                    .inspect_source(address, identity, self.row.memory_id(), scope)
                    .ok()
                    .flatten()
            });
            let reader_frontier =
                observed.and_then(|view| view.frontier.map(|stamp| stamp.through_lsn()));
            let state = match (observed, reader_frontier) {
                (None, _) => InspectReaderState::Unavailable,
                (Some(_), Some(at)) if at > frontier => InspectReaderState::Stale,
                (Some(_), Some(at))
                    if at < self.row.encoded_at_lsn
                        || (scope == LexicalScope::StatementText && at < frontier) =>
                {
                    InspectReaderState::Pending
                }
                (Some(view), _) if view.present => InspectReaderState::Visible,
                (Some(_), Some(_)) => InspectReaderState::Missing,
                (Some(_), None) => InspectReaderState::Unavailable,
            };
            sample.record(
                projection,
                &mut rows,
                Ok(InspectReaderParity {
                    backend: TraceReadBackend::Tantivy,
                    index,
                    state,
                    generation_id: generation,
                    records_frontier: frontier,
                    reader_generation_id: observed.map(|_| generation),
                    reader_frontier,
                }),
            );
            if state == InspectReaderState::Unavailable {
                sample.omit(projection, InspectSieveReason::Unavailable, 1);
            }
        }
        Ok(rows)
    }
}

struct InspectSample {
    budget: TraceBudget,
    omissions: Vec<InspectSieve>,
}

impl InspectSample {
    fn fixed_reservation() -> usize {
        use brain_core::derivation_timing::{Outcome, Stage};
        use brain_protocol::ops::memory::{
            InspectComposeUsage, InspectDerivationStage, InspectDerivationTiming,
        };

        let envelope = MemoryInspectDiagnostics {
            derivation_timing: Some(InspectDerivationTiming {
                stages: Stage::ALL
                    .into_iter()
                    .map(|stage| InspectDerivationStage {
                        stage,
                        outcome: Outcome::Cancelled,
                        elapsed_ns: u64::MAX,
                    })
                    .collect(),
                compose_usage: Some(InspectComposeUsage {
                    input: u64::MAX,
                    cached_input: u64::MAX,
                    output: u64::MAX,
                    reasoning: u64::MAX,
                }),
            }),
            occurrences: Some(TraceBudget::section_envelope()),
            relationships: Some(TraceBudget::section_envelope()),
            sieve: Some(TraceBudget::section_envelope()),
            posting_membership: Some(TraceBudget::section_envelope()),
            reader_parity: Some(TraceBudget::section_envelope()),
            neighbours: Some(TraceBudget::section_envelope()),
        };
        let max_sieve_row = InspectSieve {
            projection: InspectProjection::PostingMembership,
            reason: InspectSieveReason::MissingCitation,
            count: u64::MAX,
        };
        // Each projection has one counter per omission reason.
        trace_encoded_len(&envelope)
            + 6 * 10 * trace_encoded_len(&max_sieve_row)
            + trace_encoded_len(&EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: Vec::new(),
            })
            + 1
            + TRACE_MAX_SECTION_ROWS * (TRACE_MAX_LABEL_BYTES + 3)
    }

    fn assertion_row_allowance(
        receipt: &brain_protocol::ops::assertion_read::InspectReceiptView,
    ) -> usize {
        #[derive(serde::Serialize)]
        struct PageEnvelope {
            rows: [(); 0],
            total: u32,
            next: InspectCursor,
        }

        #[derive(serde::Serialize)]
        struct AssertionEnvelope<'a> {
            assertions: PageEnvelope,
            receipt: &'a brain_protocol::ops::assertion_read::InspectReceiptView,
        }

        let next = InspectCursor::new(InspectCollection::Assertions, 1, [0; 16], [0; 16])
            .expect("positive cursor position");
        let envelope = AssertionEnvelope {
            assertions: PageEnvelope {
                rows: [],
                total: u32::MAX,
                next,
            },
            receipt,
        };
        let reserved = Self::fixed_reservation()
            + trace_encoded_len(&"assertion_inspect")
            + trace_encoded_len(&envelope)
            // Diagnostic and assertion arrays can each grow by one header byte.
            + 7;
        TRACE_MAX_ENCODED_BYTES.saturating_sub(reserved)
    }

    fn new(assertion_inspect: Option<&AssertionInspectView>) -> Self {
        let reserved = Self::fixed_reservation()
            + assertion_inspect.map_or(0, |view| {
                trace_encoded_len(&"assertion_inspect") + trace_encoded_len(view)
            });
        Self {
            budget: TraceBudget::new(TraceLimits::default(), reserved, 7),
            omissions: Vec::new(),
        }
    }

    fn omit(&mut self, projection: InspectProjection, reason: InspectSieveReason, count: u64) {
        if let Some(row) = self
            .omissions
            .iter_mut()
            .find(|row| row.projection == projection && row.reason == reason)
        {
            row.count = row.count.saturating_add(count);
        } else {
            self.omissions.push(InspectSieve {
                projection,
                reason,
                count,
            });
        }
    }

    fn record<'a, T: serde::Serialize>(
        &mut self,
        projection: InspectProjection,
        section: &'a mut TraceSection<T>,
        row: Result<T, InspectSieveReason>,
    ) -> Option<&'a T> {
        let reason = match row {
            Ok(row) => {
                let row_limit = section.rows.len() == TRACE_MAX_SECTION_ROWS;
                if self.budget.record(section, 1, row, trace_encoded_len) {
                    return section.rows.last();
                }
                if row_limit {
                    InspectSieveReason::RowLimit
                } else {
                    InspectSieveReason::ByteLimit
                }
            }
            Err(reason) => {
                section.observed = section.observed.saturating_add(1);
                section.truncated = true;
                reason
            }
        };
        self.omit(projection, reason, 1);
        None
    }
}

/// Failures while persisting or reading a memory's durable artifact bundle.
///
/// Each redb-backed variant carries the value redb returned rather than its
/// rendered text, so a caller can classify the failure for retry through
/// [`RedbFault`] instead of parsing a message. `context` names the table and
/// the operation that produced it ("open memory_artifacts", "vector write"),
/// which is what an operator reads in a log.
#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    #[error("{context}: {source}")]
    Table {
        context: &'static str,
        #[source]
        source: redb::TableError,
    },
    #[error("{context}: {source}")]
    Storage {
        context: &'static str,
        #[source]
        source: redb::StorageError,
    },
    #[error("{context}: {source}")]
    Transaction {
        context: &'static str,
        #[source]
        source: redb::TransactionError,
    },
    #[error("{context}: {source}")]
    Commit {
        context: &'static str,
        #[source]
        source: redb::CommitError,
    },
    #[error("{context}: {source}")]
    Serialize {
        context: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("graph enrichment: {0}")]
    Enrichment(String),
    /// The bundle could not be sealed or opened. Coarse by design (**I5**): a
    /// destroyed subject key, a tampered row and a payload bound to another
    /// row are one value to a caller.
    #[error("artifact payload: {0}")]
    Payload(String),
}

impl RedbFault for ArtifactError {
    fn storage_fault(&self) -> StorageFault {
        match self {
            Self::Table { source, .. } => source.storage_fault(),
            Self::Storage { source, .. } => source.storage_fault(),
            Self::Transaction { source, .. } => source.storage_fault(),
            Self::Commit { source, .. } => source.storage_fault(),
            // This bundle is owned by the engine; a value that cannot be
            // serialized fails identically on every attempt and indicates a
            // deterministic implementation defect.
            Self::Serialize { .. } => StorageFault::Misuse,
            // The enrichment reader's taxonomy is not visible here, so an
            // unclassified failure remains retryable rather than abandoning
            // durable work on a potentially transient cause.
            Self::Enrichment(_) => StorageFault::Transient,
            // A key that is absent or destroyed answers the same way on every
            // retry, and a retry that eventually "succeeded" would mean the
            // payload landed in the clear. Misuse, so the work is abandoned
            // rather than looped.
            Self::Payload(_) => StorageFault::Misuse,
        }
    }
}

/// Edge kinds the extractor stage owns. It always recomputes the *full*
/// current committed entity/statement/relation graph on every call (via
/// [`crate::graph_enrichment::fetch_enrichment_for`]), so its merge fully
/// replaces edges of these kinds — but must leave edges of every other kind
/// (the `auto_edge` / `temporal_edge` derived edges, which share the same
/// bundle field) untouched.
const EXTRACTOR_EDGE_KINDS: [&str; 2] = ["statement", "relation"];

/// Read-modify-write one memory's artifact bundle inside `wtxn`. Reads the
/// current bundle (default when absent), applies `f`, writes it back. Commits
/// atomically with whatever else the caller's txn is doing; concurrent
/// producers are serialized by redb's write lock, so no field is lost.
///
/// The embedding is not stored in this bundle. The wire type's `vector` field is
/// hydrated from a frame at read time, so any vector set by `f` is cleared before
/// persistence.
pub fn merge_memory_artifact<F>(
    wtxn: &WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    memory_id: [u8; 16],
    f: F,
) -> Result<(), ArtifactError>
where
    F: FnOnce(&mut EncodeStageArtifact),
{
    let id = MemoryId::from_be_bytes(memory_id);
    // The whole bundle is opened and re-sealed, because a ciphertext has no
    // field to rewrite in place. A bundle that exists and does not open
    // refuses the merge rather than being replaced by one built from a
    // default — a destroyed subject key must not look like a memory that had
    // produced no artifacts.
    let opened = memory_payload::open_artifacts_in_write(wtxn, keys, id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    let mut bundle: EncodeStageArtifact = opened
        .and_then(|b| serde_json::from_slice::<EncodeStageArtifact>(&b).ok())
        .unwrap_or_default();
    f(&mut bundle);
    // Structural, not documented-and-hoped-for: whatever `f` did, the stored
    // bundle carries no embedding. A vector set here would be silently
    // unreadable, which is a far worse failure than refusing to keep it.
    bundle.vector.clear();
    prune_dangling_edges(&mut bundle);
    let json = serde_json::to_string(&bundle).map_err(|source| ArtifactError::Serialize {
        context: "artifact serialize",
        source,
    })?;
    memory_payload::put_artifacts_self_scoped(wtxn, keys, id, json.as_bytes())
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(())
}

/// Delete a memory's artifact bundle and vector pointer in
/// the caller's transaction (FORGET cascade). Missing entries are no-ops.
///
/// Removing the pointer leaves the row's sealed vector bytes in its frame
/// until compaction rewrites it. Erasure guarantees key destruction, not
/// overwriting those bytes.
pub fn delete_memory_artifact(
    wtxn: &WriteTransaction,
    memory_id: [u8; 16],
) -> Result<(), ArtifactError> {
    let id = MemoryId::from_be_bytes(memory_id);
    memory_payload::remove_artifacts(wtxn, id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    brain_metadata::memory_vector_pointer_remove(wtxn, id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(())
}

/// Store the record and analyzed keyword terms in the memory's artifact bundle.
/// Commits with its memory row; background producers merge the graph later.
pub fn put_sync_artifact(
    wtxn: &WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    memory_id: [u8; 16],
    record: EncodeStageRecord,
    keyword_fields: Vec<EncodeStageKeywordField>,
) -> Result<(), ArtifactError> {
    // Written whole rather than merged. Every producer of a `UpsertMemory`
    // phase reserves a fresh memory id first, so at apply time this id has no
    // bundle and no async producer has run against it — a read-modify-write
    // here would read `None` and merge nothing, on every single write.
    let bundle = EncodeStageArtifact {
        record: Some(record),
        keyword_fields,
        ..Default::default()
    };
    let json = serde_json::to_string(&bundle).map_err(|source| ArtifactError::Serialize {
        context: "artifact serialize",
        source,
    })?;
    memory_payload::put_artifacts_keyed(
        wtxn,
        keys,
        keying,
        MemoryId::from_be_bytes(memory_id),
        json.as_bytes(),
    )
    .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(())
}

/// Analyze `text` into the exact lexical terms the `memory_text` index will
/// match on, using the same [`build_analyzer`](brain_index::build_analyzer)
/// the shard registers on that index — so the inspection view shows the real
/// analyzed tokens (lowercased, stemmed), not a re-tokenized approximation.
/// Deduplicated in first-seen order. Empty text yields no field.
#[must_use]
pub fn analyze_memory_keywords(text: &str) -> Vec<EncodeStageKeywordField> {
    use tantivy::tokenizer::TokenStream;

    let mut analyzer = brain_index::build_analyzer();
    let mut stream = analyzer.token_stream(text);
    let mut seen = std::collections::HashSet::new();
    let mut terms: Vec<String> = Vec::new();
    while stream.advance() {
        let t = &stream.token().text;
        if seen.insert(t.clone()) {
            terms.push(t.clone());
        }
    }
    if terms.is_empty() {
        return Vec::new();
    }
    vec![EncodeStageKeywordField {
        field: "memory_text".to_string(),
        terms,
    }]
}

/// Assemble the typed-graph portion of the bundle by reading back the
/// committed graph for `memory_id`, then merge it in. Called by the extractor
/// worker **after** its graph commit, so the read sees the entities /
/// statements / relations it just wrote. Uses the same enrichment resolver
/// RECALL uses, so the content is real (canonical names, predicates,
/// confidences) rather than raw counts. Derives the memory's `(namespace,
/// space)` scope from its own row so the enrichment stays tenant-scoped.
///
/// Best-effort: a read or merge failure returns `Err` for the caller to log,
/// never blocks the durable graph write (which already committed).
///
/// Returns the number of graph edges skipped because an entity endpoint did
/// not resolve to a node — they are never persisted against the nil id; the
/// caller counts them.
pub fn merge_graph_from_committed(
    metadata: &MetadataDb,
    memory_id: MemoryId,
) -> Result<usize, ArtifactError> {
    let (graph, unresolved) = {
        let rtxn = metadata
            .read_txn()
            .map_err(|source| ArtifactError::Transaction {
                context: "graph merge read_txn",
                source,
            })?;
        let Some(scope) = memory_scope(&rtxn, memory_id)? else {
            // Memory row gone (e.g. hard-forgotten between commit and merge):
            // nothing to enrich, and the bundle was purged with the row.
            return Ok(0);
        };
        let keys = metadata
            .entity_keys()
            .map_err(|e| ArtifactError::Enrichment(e.to_string()))?;
        let enr =
            crate::graph_enrichment::fetch_enrichment_for(&[memory_id], scope, None, &rtxn, keys)
                .map_err(|e| ArtifactError::Enrichment(e.to_string()))?;
        enrichment_to_graph_counted(enr.into_iter().next())
    };

    let wtxn = metadata
        .write_txn()
        .map_err(|source| ArtifactError::Transaction {
            context: "graph merge write_txn",
            source,
        })?;
    merge_memory_artifact(
        &wtxn,
        metadata.subject_keys(),
        memory_id.to_be_bytes(),
        |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                graph.nodes,
                graph.edges,
            ));
        },
    )?;
    wtxn.commit().map_err(|source| ArtifactError::Commit {
        context: "graph merge commit",
        source,
    })?;
    Ok(unresolved)
}

/// Merge derived memory↔memory edges (`SimilarTo` from `auto_edge`,
/// `FollowedBy` from `temporal_edge`) into the bundle's shared `graph`
/// field, resolving each linked memory's text into a `"memory"`-kind
/// [`EncodeGraphNode`] so the bundle is self-contained (matching how
/// [`merge_graph_from_committed`] resolves canonical entity names inline
/// rather than deferring to a later read-time enrichment call). `memory_id`
/// is the memory this bundle belongs to (the source for `auto_edge`, the
/// successor for `temporal_edge`); `links` are `(from, to, weight)`
/// triples oriented to match the real edge direction the cycle wrote, and
/// `edge_kind` is `"similar_to"` or `"followed_by"`.
///
/// Unlike `merge_graph_from_committed` (which recomputes and replaces the
/// *entire* entity/statement/relation graph on every call, since it always
/// re-reads the full committed set), an `auto_edge`/`temporal_edge` cycle
/// only ever sees one cycle's worth of new links — a memory's out-edge
/// budget accumulates across many cycles — so this merge **appends**
/// rather than replaces, deduping on `(source, target, kind)` so a retried
/// cycle (or a repeated merge call for the same edge) doesn't grow the
/// bundle without bound. Edges of every other kind are always left
/// untouched.
///
/// Best-effort like its siblings: opens its own read+write txn pair (these
/// workers run off the ack path); a failure here never blocks the edge
/// write itself, which already committed via `submit(Write)`. A no-op
/// (`Ok(())`, no txn opened) when `links` is empty.
pub fn merge_edge_links(
    metadata: &MetadataDb,
    memory_id: MemoryId,
    edge_kind: &str,
    links: &[(MemoryId, MemoryId, f32)],
) -> Result<(), ArtifactError> {
    if links.is_empty() {
        return Ok(());
    }

    let (nodes, edges) = {
        let rtxn = metadata
            .read_txn()
            .map_err(|source| ArtifactError::Transaction {
                context: "edge merge read_txn",
                source,
            })?;
        // Self-scoped, like `merge_graph_from_committed`: an edge cycle runs
        // post-commit across every namespace store and holds no caller scope,
        // so the memory row is the authority on the scope its text is sealed
        // under. A memory this store does not own is a `NoRow` refusal, which
        // is what makes "try each store until one succeeds" correct.
        let Some(scope) = memory_scope(&rtxn, memory_id)? else {
            return Ok(());
        };
        let texts = brain_metadata::TextReader::open(&rtxn, metadata.subject_keys(), scope)
            .map_err(|e| ArtifactError::Payload(e.to_string()))?;

        let mut seen: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
        let mut nodes = Vec::new();
        for (from, to, _weight) in links {
            for id in [*from, *to] {
                let key = id.to_be_bytes();
                if seen.insert(key) {
                    // A node whose text does not open refuses the merge: a
                    // blank display name would put an erased subject's node
                    // in the bundle looking like a memory with no text.
                    let name = texts
                        .get_string(id)
                        .map_err(|e| ArtifactError::Payload(e.to_string()))?
                        .map(|s| memory_text_preview(&s));
                    nodes.push(EncodeGraphNode {
                        id: key,
                        name,
                        kind: "memory".to_string(),
                        type_qname: String::new(),
                    });
                }
            }
        }
        let edges: Vec<EncodeGraphEdge> = links
            .iter()
            .map(|(from, to, weight)| EncodeGraphEdge {
                source: from.to_be_bytes(),
                target: to.to_be_bytes(),
                predicate: edge_kind.to_string(),
                kind: edge_kind.to_string(),
                confidence: *weight,
                polarity: None,
                modality: None,
                // A derived similarity / adjacency edge records no event.
                event_at_unix_nanos: None,
            })
            .collect();
        (nodes, edges)
    };

    let wtxn = metadata
        .write_txn()
        .map_err(|source| ArtifactError::Transaction {
            context: "edge merge write_txn",
            source,
        })?;
    merge_memory_artifact(
        &wtxn,
        metadata.subject_keys(),
        memory_id.to_be_bytes(),
        |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(append_owned_edges(existing, nodes, edges));
        },
    )?;
    wtxn.commit().map_err(|source| ArtifactError::Commit {
        context: "edge merge commit",
        source,
    })?;
    Ok(())
}

/// Replace every edge whose `kind` is in `owned_kinds` with `new_edges`,
/// leaving edges of every other kind untouched. Nodes are unioned, deduped
/// by id (first write wins — a node's display name shouldn't change
/// depending on which producer happened to add it first).
fn replace_owned_edges(
    mut graph: EncodeStageGraph,
    owned_kinds: &[&str],
    new_nodes: Vec<EncodeGraphNode>,
    new_edges: Vec<EncodeGraphEdge>,
) -> EncodeStageGraph {
    graph
        .edges
        .retain(|e| !owned_kinds.contains(&e.kind.as_str()));
    for node in new_nodes {
        if !graph.nodes.iter().any(|n| n.id == node.id) {
            graph.nodes.push(node);
        }
    }
    graph.edges.extend(new_edges);
    graph
}

/// Append `new_edges` to `graph`, deduping against edges already present
/// with the same `(source, target, kind)` triple. Never removes anything —
/// safe to call incrementally across many worker cycles. Nodes are unioned,
/// deduped by id.
fn append_owned_edges(
    mut graph: EncodeStageGraph,
    new_nodes: Vec<EncodeGraphNode>,
    new_edges: Vec<EncodeGraphEdge>,
) -> EncodeStageGraph {
    for node in new_nodes {
        if !graph.nodes.iter().any(|n| n.id == node.id) {
            graph.nodes.push(node);
        }
    }
    for edge in new_edges {
        let dup = graph
            .edges
            .iter()
            .any(|e| e.source == edge.source && e.target == edge.target && e.kind == edge.kind);
        if !dup {
            graph.edges.push(edge);
        }
    }
    graph
}

/// Truncate a memory's text to a short preview for a graph-node label — the
/// bundle need not carry the linked memory's entire (possibly long) text,
/// just enough to identify it in a renderer. Truncates on a char boundary.
fn memory_text_preview(text: &str) -> String {
    const MAX_PREVIEW_CHARS: usize = 160;
    if text.chars().count() <= MAX_PREVIEW_CHARS {
        return text.to_string();
    }
    let mut preview: String = text.chars().take(MAX_PREVIEW_CHARS).collect();
    preview.push('…');
    preview
}

/// Read a memory's durable write-artifact bundle, if one exists. Used by the
/// traced ENCODE path to fold the durable keyword terms + the
/// settled graph back into the live trace, so `trace = true` returns the same
/// complete picture `MEMORY_INSPECT` would (at the cost of waiting for the
/// async producers — the caller polls this until the bundle is complete).
pub fn read_memory_artifact(
    metadata: &MetadataDb,
    scope: brain_metadata::RowScope,
    memory_id: MemoryId,
) -> Result<Option<EncodeStageArtifact>, ArtifactError> {
    let rtxn = metadata
        .read_txn()
        .map_err(|source| ArtifactError::Transaction {
            context: "artifact read_txn",
            source,
        })?;
    let artifacts = brain_metadata::ArtifactReader::open(&rtxn, metadata.subject_keys(), scope)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(artifacts
        .get(memory_id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?
        .and_then(|b| serde_json::from_slice::<EncodeStageArtifact>(&b).ok()))
}

/// Whether this memory's bundle still holds extractor-owned graph edges
/// (`statement` / `relation`).
///
/// Exists for one caller: the extractor's post-commit merge gate. That gate
/// skips the merge when extraction produced nothing, which is right for a
/// memory that never had a graph — but wrong for a RE-extraction, where the
/// bundle holds the PREVIOUS run's edges and "produced nothing" is exactly
/// the case that must clear them. Without this check a memory whose
/// re-extraction fails keeps serving its stale graph to `MEMORY_INSPECT`
/// forever, and re-running extraction can never repair it.
///
/// Read-only and cheap: one point lookup on the bundle, taken only on the
/// zero-count path, so the common "nothing extracted, nothing there before"
/// case still costs no write txn.
#[must_use]
pub fn artifact_holds_extractor_graph(metadata: &MetadataDb, memory_id: MemoryId) -> bool {
    // Self-scoped, like `merge_graph_from_committed`: the gate runs
    // post-commit inside the extractor, which holds no caller scope, and the
    // memory row is the authority on the scope its bundle is sealed under.
    let scope = match metadata.read_txn() {
        Ok(rtxn) => match memory_scope(&rtxn, memory_id) {
            Ok(Some(s)) => s,
            _ => return false,
        },
        Err(_) => return false,
    };
    match read_memory_artifact(metadata, scope, memory_id) {
        Ok(Some(bundle)) => bundle.graph.is_some_and(|g| {
            g.edges
                .iter()
                .any(|e| EXTRACTOR_EDGE_KINDS.contains(&e.kind.as_str()))
        }),
        // Absent bundle → nothing to clear. A read error is reported as
        // "nothing there": the merge is best-effort and the caller logs, so
        // guessing `true` would only add a doomed write txn.
        _ => false,
    }
}

/// Read a memory's `(namespace, space)` scope from its metadata row.
/// `None` when the row is absent (forgotten / never existed).
fn memory_scope(
    rtxn: &redb::ReadTransaction,
    memory_id: MemoryId,
) -> Result<Option<brain_metadata::RowScope>, ArtifactError> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|source| ArtifactError::Table {
            context: "open memories",
            source,
        })?;
    let scope = table
        .get(&memory_id.to_be_bytes())
        .map_err(|source| ArtifactError::Storage {
            context: "memory read",
            source,
        })?
        .map(|g| {
            let m = g.value();
            brain_metadata::RowScope::from_bytes(m.namespace_id, m.space_id_bytes)
        });
    Ok(scope)
}

/// Convert one memory's [`GraphEnrichment`](brain_protocol::envelope::response::GraphEnrichment)
/// into the bundle's [`EncodeStageGraph`]. Entities become nodes (they carry
/// ids); statement objects and relation endpoints are matched back to those
/// node ids by canonical name so edges reference real nodes when possible. A
/// statement object the enrichment didn't surface as an entity is a literal
/// value (e.g. "favorite color is **blue**") — it gets a synthetic
/// `"literal"` node (deduped by id within this call) carrying the real text,
/// so the bundle's edge points at a real node instead of the all-zero
/// placeholder.
///
/// An edge whose entity endpoint does not resolve to a node (a statement
/// subject beyond the entity cap; a relation endpoint that is not an entity
/// this memory mentions — the enrichment walks ALL relations incident to a
/// mentioned entity, including ones another memory wrote, e.g. the space
/// self-entity's `works_at`) is SKIPPED, never emitted against the nil id:
/// a persisted edge to `00000000-…` is a dangling edge no reader can render.
/// Drop graph edges whose endpoints are not nodes of the bundle.
///
/// Enforced HERE, at the single write boundary, rather than in each producer:
/// every path that touches a bundle goes through `merge_memory_artifact`, so
/// the invariant "a persisted edge names two nodes of this bundle" holds no
/// matter which worker wrote last — and an old bundle is repaired the next
/// time anything touches it.
///
/// The producers already skip an edge they cannot resolve. What they cannot do
/// is fix a bundle written before they learned to: `merge_graph_from_committed`
/// only runs when extraction produced something, and extraction produces
/// nothing when a tier is down (no LLM key, say), so a re-extract of an
/// already-extracted memory leaves the old edges in place. On a real corpus
/// that surfaced in MEMORY_INSPECT as
/// `00000000-0000-0000-0000-000000000000 -brain:works_at-> Priya Sharma`:
/// a relation that reads correctly from the typed-graph tables and is
/// unrenderable here, because the reader has no node to name.
fn prune_dangling_edges(bundle: &mut EncodeStageArtifact) {
    let Some(graph) = bundle.graph.as_mut() else {
        return;
    };
    let known: std::collections::HashSet<[u8; 16]> = graph.nodes.iter().map(|n| n.id).collect();
    graph
        .edges
        .retain(|e| known.contains(&e.source) && known.contains(&e.target));
}

#[cfg(test)]
pub fn enrichment_to_graph(
    enr: Option<brain_protocol::envelope::response::GraphEnrichment>,
) -> EncodeStageGraph {
    enrichment_to_graph_counted(enr).0
}

/// [`enrichment_to_graph`] plus the number of edges skipped because an
/// entity endpoint did not resolve to a node.
fn enrichment_to_graph_counted(
    enr: Option<brain_protocol::envelope::response::GraphEnrichment>,
) -> (EncodeStageGraph, usize) {
    let Some(enr) = enr else {
        return (EncodeStageGraph::default(), 0);
    };
    let mut unresolved = 0usize;

    let mut nodes: Vec<EncodeGraphNode> = enr
        .entities
        .iter()
        .map(|e| EncodeGraphNode {
            id: e.id,
            name: e.name.clone(),
            kind: "entity".to_string(),
            type_qname: e.type_qname.clone(),
        })
        .collect();

    // Canonical-name → node id, for wiring edge endpoints back to nodes. Only
    // named entities are keyed: an unnamed one has no name to be found by, and
    // keying it under a stand-in would wire every unnamed endpoint to it.
    let id_by_name: std::collections::HashMap<&str, [u8; 16]> = enr
        .entities
        .iter()
        .filter_map(|e| e.name.as_deref().map(|name| (name, e.id)))
        .collect();
    let lookup = |name: Option<&str>| -> Option<[u8; 16]> { id_by_name.get(name?).copied() };

    let mut seen_literals: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
    let mut edges: Vec<EncodeGraphEdge> = Vec::new();
    // Statements (subject → object via predicate); a non-entity object is a
    // literal value and gets its own synthetic node.
    for s in &enr.statements {
        let Some(source) = lookup(s.subject_name.as_deref()) else {
            unresolved += 1;
            continue;
        };
        // Entity-ness comes from the statement, never from the label. A
        // literal whose text happens to equal an entity's canonical name is
        // still a literal: matching by name drew `clone_status =
        // "trello-clone-v7"` as an edge INTO the trello-clone-v7 entity,
        // showing a self-referential link the store never held. It also
        // picked arbitrarily between same-named entities.
        //
        // An entity object whose node is not in this enrichment gets one
        // minted from the id + label, rather than being left to dangle and
        // swept away by `prune_dangling_edges` — a rendering gap must not
        // silently delete a statement the store holds.
        // No name fallback: `None` means "not an entity", and falling back
        // to a name match would reinstate the exact bug — a literal whose
        // text equals an entity's name would resolve to that entity again.
        // There is no older-peer case to protect: this enrichment is built
        // in-process by `fetch_enrichment_for`, not read off the wire.
        let entity_target = s.object_entity_id;
        if let Some(id) = entity_target {
            if !nodes.iter().any(|n| n.id == id) {
                nodes.push(EncodeGraphNode {
                    id,
                    name: s.object_label.clone(),
                    kind: "entity".to_string(),
                    type_qname: String::new(),
                });
            }
        }
        let target = match entity_target {
            Some(id) => id,
            None => {
                // A literal always carries its label; one without is a
                // statement this enrichment cannot render.
                let Some(label) = s.object_label.as_deref() else {
                    unresolved += 1;
                    continue;
                };
                let lit_id = crate::graph_literal::literal_node_id(&source, &s.predicate, label);
                if seen_literals.insert(lit_id) {
                    nodes.push(EncodeGraphNode {
                        id: lit_id,
                        name: s.object_label.clone(),
                        kind: "literal".to_string(),
                        type_qname: String::new(),
                    });
                }
                lit_id
            }
        };
        edges.push(EncodeGraphEdge {
            source,
            target,
            predicate: s.predicate.clone(),
            kind: "statement".to_string(),
            confidence: s.confidence,
            polarity: None,
            modality: None,
            event_at_unix_nanos: s.event_at_unix_nanos,
        });
    }
    // Typed relations (from → to via relation-type predicate).
    for r in &enr.relations {
        let (Some(source), Some(target)) =
            (lookup(r.from_name.as_deref()), lookup(r.to_name.as_deref()))
        else {
            unresolved += 1;
            continue;
        };
        edges.push(EncodeGraphEdge {
            source,
            target,
            predicate: r.predicate.clone(),
            kind: "relation".to_string(),
            confidence: 1.0,
            polarity: Some(r.polarity),
            modality: Some(r.modality),
            // A typed relation row carries no event time of its own.
            event_at_unix_nanos: None,
        });
    }

    (EncodeStageGraph { nodes, edges }, unresolved)
}

/// Build the sync [`EncodeStageRecord`] from the fields in hand at apply time.
/// `lsn` is left `0` here — the durable log position isn't assigned until the
/// WAL append inside `submit`, and the live ENCODE trace carries the real lsn
/// on its `persist` stage. The record's other fields are authoritative.
#[must_use]
pub fn sync_record(
    memory_id: [u8; 16],
    kind_byte: u8,
    salience: f32,
    ingested_at: u64,
    created_at: Option<&CreatedAt>,
    vector_dim: u32,
    text_len: u32,
) -> EncodeStageRecord {
    EncodeStageRecord {
        // The parameter is the redb key (big-endian bytes); the wire carries
        // the id itself.
        memory_id: u128::from_be_bytes(memory_id),
        kind: kind_byte,
        salience,
        ingested_at,
        created_at: created_at.map(CreatedAtView::from),
        vector_dim,
        text_len,
        lsn: 0,
    }
}

/// Project the packed time and scoped anchor carried by the winning posting.
pub fn project_promoted_assertion(
    id: AssertionId,
    posting: brain_metadata::EventPostingTime,
    visible_text: Option<&str>,
) -> Result<PromotedAssertionView, OpError> {
    if posting
        .assertion_id(id.memory_id())
        .map_err(inspect_storage)?
        != id
    {
        return Err(inspect_storage(
            "promoted assertion does not match its posting",
        ));
    }
    let time = posting
        .event_time()
        .map_err(inspect_storage)?
        .map(|time| {
            let anchor = time
                .anchor
                .map(|(ordinal, relation)| AssertionTimeAnchorView {
                    target: id.key().assertion_id(ordinal),
                    relation,
                    offset: None,
                });
            // Exchange text can end before the span in the complete source.
            let visible_text =
                visible_text.filter(|text| time.span.is_some_and(|span| span.slice(text).is_ok()));
            PromotedTimeView::new(
                time.bounds,
                time.precision,
                time.approximate,
                time.span,
                anchor,
                visible_text,
            )
            .map_err(inspect_storage)
        })
        .transpose()?;
    Ok(PromotedAssertionView {
        assertion_id: id,
        time,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::nodes::assertion::{Modality, Polarity};
    use brain_metadata::db::MetadataReopenCause;
    use brain_metadata::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
    use brain_protocol::envelope::response::{
        EncodeStageArtifact, EnrichedEntity, EnrichedRelation, EnrichedStatement, GraphEnrichment,
    };
    use redb::ReadableTable;
    use tempfile::TempDir;

    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(fixture_keys()));
        (dir, db)
    }

    fn fixture_keys() -> brain_metadata::InMemoryEntityKeys {
        brain_metadata::tables::entity_mention::fixture_entity_keys()
    }

    /// The memory row a bundle belongs to.
    ///
    /// A bundle is a payload under the memory's own subject's data key, so
    /// there is no bundle without a row to name that subject. Every fixture
    /// here therefore writes one first — which is the write path's own rule,
    /// not a test convenience.
    fn seed_row(wtxn: &WriteTransaction, id: [u8; 16], subject: Option<brain_metadata::SubjectId>) {
        use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
        let mid = MemoryId::from_be_bytes(id);
        let row = MemoryMetadata::new_active(
            mid,
            brain_core::NamespaceId::SYSTEM,
            brain_core::SpaceId::from([0u8; 16]),
            brain_core::SessionId::from(0),
            mid.slot(),
            mid.version(),
            subject.map(|s| MemorySubject::new(s).expect("not the knowledge base")),
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_000,
        );
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id, row)
            .unwrap();
    }

    /// `seed_row` under the fixture subject, so the bundle is really sealed.
    fn seed_sealed_row(wtxn: &WriteTransaction, id: [u8; 16]) {
        seed_row(
            wtxn,
            id,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        );
    }

    fn keying_for(wtxn: &WriteTransaction, id: [u8; 16]) -> brain_metadata::MemoryKeying {
        brain_metadata::tables::memory_payload::keying_of_row_in_write(
            wtxn,
            MemoryId::from_be_bytes(id),
        )
        .unwrap()
    }

    fn read_bundle(db: &MetadataDb, id: [u8; 16]) -> Option<EncodeStageArtifact> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::ArtifactReader::open(
            &rtxn,
            db.subject_keys(),
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16]),
        )
        .unwrap()
        .get(MemoryId::from_be_bytes(id))
        .unwrap()
        .and_then(|b| serde_json::from_slice::<EncodeStageArtifact>(&b).ok())
    }

    /// The fail-open audit, artifact merge.
    ///
    /// `merge_memory_artifact` read the stored bundle with
    /// `.and_then(|g| serde_json::from_str(..).ok()).unwrap_or_default()`.
    /// With the bundle sealed, a destroyed subject key would have produced an
    /// `Err` the `.ok()` swallowed, the merge would have started from
    /// `EncodeStageArtifact::default()`, and the next write would have
    /// REPLACED an erased subject's ciphertext with a fresh bundle under a
    /// key that no longer exists — losing the only record that the row was
    /// ever sealed.
    #[test]
    fn a_bundle_that_does_not_open_refuses_the_merge_instead_of_starting_from_default() {
        let (_dir, mut db) = open_db();
        let id = [0x4Du8; 16];

        {
            let wtxn = db.write_txn().unwrap();
            seed_sealed_row(&wtxn, id);
            put_sync_artifact(
                &wtxn,
                Some(&fixture_keys()),
                &keying_for(&wtxn, id),
                id,
                sync_record(id, 1, 0.5, 100, None, 1, 4),
                vec![],
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert!(
            read_bundle(&db, id).is_some(),
            "a live key reads the bundle"
        );

        let mut erased = fixture_keys();
        erased.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
        db.set_entity_keys(std::sync::Arc::new(erased));

        let erased_keys = {
            let mut k = fixture_keys();
            k.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
            k
        };
        let wtxn = db.write_txn().unwrap();
        let err = merge_memory_artifact(&wtxn, Some(&erased_keys), id, |b| {
            b.keyword_fields = vec![EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: vec!["this must not land".into()],
            }];
        })
        .expect_err("a bundle that will not open must refuse the merge");
        assert!(
            matches!(err, ArtifactError::Payload(_)),
            "the refusal is the payload's, not a storage fault: {err}"
        );
        drop(wtxn);

        // And nothing was overwritten: the ciphertext is still there, so the
        // row is still provably sealed under a destroyed key.
        let rtxn = db.read_txn().unwrap();
        assert!(
            matches!(
                rtxn.open_table(MEMORY_ARTIFACTS_TABLE)
                    .unwrap()
                    .get(&id)
                    .unwrap()
                    .expect("the row survives")
                    .value(),
                brain_metadata::MemoryPayload::Subject(_)
            ),
            "a refused merge leaves the original ciphertext in place"
        );
    }

    /// And the read side refuses too, rather than answering `Ok(None)` —
    /// which is the answer a memory that produced no bundle gives, and the
    /// one `MEMORY_INSPECT` renders as an empty-artifact success.
    #[test]
    fn read_memory_artifact_refuses_a_bundle_that_does_not_open() {
        let (_dir, mut db) = open_db();
        let id = [0x4Eu8; 16];
        let mid = MemoryId::from_be_bytes(id);
        let scope =
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16]);

        {
            let wtxn = db.write_txn().unwrap();
            seed_sealed_row(&wtxn, id);
            put_sync_artifact(
                &wtxn,
                Some(&fixture_keys()),
                &keying_for(&wtxn, id),
                id,
                sync_record(id, 1, 0.5, 100, None, 1, 4),
                vec![],
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert!(read_memory_artifact(&db, scope, mid).unwrap().is_some());

        let mut erased = fixture_keys();
        erased.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
        db.set_entity_keys(std::sync::Arc::new(erased));

        let err = read_memory_artifact(&db, scope, mid)
            .expect_err("an unreadable bundle must refuse, not read as absent");
        assert!(matches!(err, ArtifactError::Payload(_)), "{err}");
    }

    /// The sync bundle carries the record and terms, with no embedded vector.
    #[test]
    fn sync_write_keeps_the_embedding_out_of_the_bundle() {
        let (_dir, db) = open_db();
        let id = [7u8; 16];
        let record = sync_record(id, 1, 0.5, 100, None, brain_embed::VECTOR_DIM as u32, 12);
        let keywords = analyze_memory_keywords("The Quick Brown Fox");

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            record,
            keywords,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let b = read_bundle(&db, id).expect("bundle present");
        assert!(
            b.vector.is_empty(),
            "the bundle must not carry a copy of the embedding"
        );
        assert_eq!(b.record.as_ref().unwrap().kind, 1);
        assert_eq!(b.record.as_ref().unwrap().text_len, 12);
        assert_eq!(b.keyword_fields.len(), 1);
        assert!(!b.keyword_fields[0].terms.is_empty());
    }

    #[test]
    fn later_merge_preserves_earlier_fields() {
        // The incremental design: a graph merge must not clobber the sync
        // record an earlier producer wrote.
        let (_dir, db) = open_db();
        let id = [9u8; 16];
        let record = sync_record(id, 0, 0.5, 1, None, brain_embed::VECTOR_DIM as u32, 4);

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            record,
            Vec::new(),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |bundle| {
            bundle.keyword_fields = vec![EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: vec!["who".into()],
            }];
        })
        .unwrap();
        wtxn.commit().unwrap();

        let b = read_bundle(&db, id).expect("bundle present");
        assert!(b.record.is_some(), "sync record survived the merge");
        assert_eq!(b.keyword_fields[0].terms, vec!["who".to_string()]);
    }

    #[test]
    fn delete_removes_the_bundle_without_a_vector_pointer() {
        let (_dir, db) = open_db();
        let id = [3u8; 16];
        let record = sync_record(id, 0, 0.5, 1, None, 1, 1);

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            record,
            Vec::new(),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert!(read_bundle(&db, id).is_some());
        {
            let rtxn = db.read_txn().unwrap();
            assert!(
                brain_metadata::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(id))
                    .unwrap()
                    .is_none(),
            );
        }

        let wtxn = db.write_txn().unwrap();
        delete_memory_artifact(&wtxn, id).unwrap();
        wtxn.commit().unwrap();
        assert!(read_bundle(&db, id).is_none(), "bundle purged");
        {
            let rtxn = db.read_txn().unwrap();
            assert!(
                brain_metadata::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(id))
                    .unwrap()
                    .is_none(),
            );
        }

        // Deleting an absent bundle is a no-op success (FORGET leniency).
        let wtxn = db.write_txn().unwrap();
        delete_memory_artifact(&wtxn, id).unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn keyword_analysis_dedups_and_skips_empty() {
        assert!(analyze_memory_keywords("   ").is_empty());
        let fields = analyze_memory_keywords("fox fox FOX");
        assert_eq!(fields.len(), 1);
        // The shared analyzer lowercases, so all three collapse to one term.
        assert_eq!(fields[0].terms.len(), 1, "duplicate terms deduped");
    }

    /// A memory and its text. The row comes first because a text is a payload
    /// under the memory's own subject's data key, and the row is the only
    /// thing that names that subject — so a text with no row is unreadable by
    /// construction, not merely untidy.
    fn put_text(db: &MetadataDb, id: [u8; 16], text: &str) {
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            Some(&fixture_keys()),
            MemoryId::from_be_bytes(id),
            text.as_bytes(),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn merge_edge_links_writes_real_target_and_weight_not_just_a_count() {
        let (_dir, db) = open_db();
        let source = [1u8; 16];
        let target = [2u8; 16];
        put_text(&db, source, "Priya works at Stripe.");
        put_text(&db, target, "Priya joined Stripe last year.");

        let links = vec![(
            MemoryId::from_be_bytes(source),
            MemoryId::from_be_bytes(target),
            0.91_f32,
        )];
        merge_edge_links(&db, MemoryId::from_be_bytes(source), "similar_to", &links).unwrap();

        let b = read_bundle(&db, source).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        assert_eq!(graph.nodes.len(), 2, "both endpoints resolved as nodes");
        let target_node = graph
            .nodes
            .iter()
            .find(|n| n.id == target)
            .expect("target node present");
        assert_eq!(target_node.kind, "memory");
        assert_eq!(
            target_node.name.as_deref(),
            Some("Priya joined Stripe last year.")
        );

        assert_eq!(graph.edges.len(), 1);
        let edge = &graph.edges[0];
        assert_eq!(edge.source, source);
        assert_eq!(edge.target, target);
        assert_eq!(edge.kind, "similar_to");
        assert!(
            (edge.confidence - 0.91).abs() < 1e-6,
            "real similarity weight carried, not a bare count"
        );
    }

    #[test]
    fn merge_edge_links_accumulates_across_cycles_and_dedups_retries() {
        let (_dir, db) = open_db();
        let source = [3u8; 16];
        let n1 = [4u8; 16];
        let n2 = [5u8; 16];
        put_text(&db, source, "s");
        put_text(&db, n1, "n1");
        put_text(&db, n2, "n2");
        let id = MemoryId::from_be_bytes;

        // Cycle 1: one neighbour.
        merge_edge_links(&db, id(source), "similar_to", &[(id(source), id(n1), 0.9)]).unwrap();
        // Cycle 2: a different neighbour — must accumulate, not replace.
        merge_edge_links(&db, id(source), "similar_to", &[(id(source), id(n2), 0.86)]).unwrap();
        // A retry of cycle 1 (e.g. worker restart) must not duplicate.
        merge_edge_links(&db, id(source), "similar_to", &[(id(source), id(n1), 0.9)]).unwrap();

        let b = read_bundle(&db, source).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        assert_eq!(graph.edges.len(), 2, "accumulated, deduped on retry");
        assert_eq!(graph.nodes.len(), 3, "source + two neighbours, deduped");
    }

    #[test]
    fn edge_merge_and_graph_merge_never_clobber_each_other() {
        // Simulates the extractor writing statement/relation edges into the
        // shared `graph` field, then auto_edge merging similar_to edges into
        // the SAME bundle — neither producer's edges may disappear.
        let (_dir, db) = open_db();
        let mid = [6u8; 16];
        let other = [7u8; 16];
        put_text(&db, mid, "m");
        put_text(&db, other, "o");

        // Extractor-shaped write: goes through the same replace-only-owned-
        // kinds path `merge_graph_from_committed` uses.
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, mid);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), mid, |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                // BOTH endpoints are nodes. A real producer never emits an
                // edge naming a node it does not also add — `enrichment_to_
                // graph_counted` takes its endpoints from the entity set (or
                // a synthetic literal node it pushes), and `merge_edge_links`
                // adds a node per endpoint. The write boundary now enforces
                // that, so a fixture that skipped the source node was
                // asserting on a shape no producer emits.
                vec![
                    EncodeGraphNode {
                        id: mid,
                        name: Some("m".to_string()),
                        kind: "memory".to_string(),
                        type_qname: String::new(),
                    },
                    EncodeGraphNode {
                        id: other,
                        name: Some("Acme Corp".to_string()),
                        kind: "entity".to_string(),
                        type_qname: "brain:Org".to_string(),
                    },
                ],
                vec![EncodeGraphEdge {
                    source: mid,
                    target: other,
                    predicate: "brain:worksAt".to_string(),
                    kind: "statement".to_string(),
                    confidence: 0.8,
                    polarity: None,
                    modality: None,
                    event_at_unix_nanos: None,
                }],
            ));
        })
        .unwrap();
        wtxn.commit().unwrap();

        // auto_edge merges a similar_to edge into the same bundle.
        merge_edge_links(
            &db,
            MemoryId::from_be_bytes(mid),
            "similar_to",
            &[(
                MemoryId::from_be_bytes(mid),
                MemoryId::from_be_bytes(other),
                0.95,
            )],
        )
        .unwrap();

        let b = read_bundle(&db, mid).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        let kinds: std::collections::HashSet<&str> =
            graph.edges.iter().map(|e| e.kind.as_str()).collect();
        assert!(
            kinds.contains("statement"),
            "extractor's edge survived auto_edge's merge"
        );
        assert!(
            kinds.contains("similar_to"),
            "auto_edge's edge is present alongside the extractor's"
        );
        assert_eq!(graph.edges.len(), 2);

        // Re-running the extractor merge (recomputing its full current
        // graph) must not drop the similar_to edge auto_edge added.
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, mid);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), mid, |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                vec![EncodeGraphNode {
                    id: other,
                    name: Some("Acme Corp".to_string()),
                    kind: "entity".to_string(),
                    type_qname: "brain:Org".to_string(),
                }],
                vec![EncodeGraphEdge {
                    source: mid,
                    target: other,
                    predicate: "brain:worksAt".to_string(),
                    kind: "statement".to_string(),
                    confidence: 0.8,
                    polarity: None,
                    modality: None,
                    event_at_unix_nanos: None,
                }],
            ));
        })
        .unwrap();
        wtxn.commit().unwrap();

        let b = read_bundle(&db, mid).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        let kinds: std::collections::HashSet<&str> =
            graph.edges.iter().map(|e| e.kind.as_str()).collect();
        assert!(
            kinds.contains("similar_to"),
            "auto_edge's edge survives a re-run of the extractor's replace-own-kind merge"
        );
        assert_eq!(graph.edges.len(), 2, "no duplicate statement edge either");
    }

    fn priya_id() -> [u8; 16] {
        [1u8; 16]
    }

    /// "Priya's favorite color is blue." — the object is a literal with no
    /// same-named entity in the enrichment.
    fn literal_object_enrichment() -> GraphEnrichment {
        GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: priya_id(),
                name: Some("Priya".into()),
                type_qname: "brain:person".into(),
            }],
            statements: vec![EnrichedStatement {
                object_entity_id: None,
                id: [2u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "favorite_color".into(),
                object_label: Some("blue".into()),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        }
    }

    /// The live failure: `clone_status = "trello-clone-v7"` is a TEXT value
    /// whose content equals the subject entity's own name.
    fn literal_colliding_with_entity_name() -> GraphEnrichment {
        GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: priya_id(),
                name: Some("trello-clone-v7".into()),
                type_qname: "CloneEnv".into(),
            }],
            statements: vec![EnrichedStatement {
                id: [3u8; 16],
                subject_name: Some("trello-clone-v7".into()),
                predicate: "mirror:clone_status".into(),
                // Stored as Value(Text(...)) — hence no entity id.
                object_label: Some("trello-clone-v7".into()),
                object_entity_id: None,
                confidence: 0.92,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        }
    }

    #[test]
    fn a_literal_whose_text_matches_an_entity_name_is_not_drawn_as_an_edge_to_it() {
        // Matching the object by NAME invented a self-referential edge for a
        // plain text value, so MEMORY_INSPECT showed a link the store never
        // held. Entity-ness now comes from the statement's object id.
        let graph = enrichment_to_graph(Some(literal_colliding_with_entity_name()));

        let edge = &graph.edges[0];
        assert_ne!(
            edge.target, edge.source,
            "a text value must not resolve to the subject entity"
        );
        let target = graph
            .nodes
            .iter()
            .find(|n| n.id == edge.target)
            .expect("target node present");
        assert_eq!(target.kind, "literal");
        assert_eq!(target.name.as_deref(), Some("trello-clone-v7"));
    }

    #[test]
    fn an_entity_object_is_wired_by_id_not_by_label() {
        // The converse: a real entity object must still produce an entity
        // edge — and by id, so two entities sharing a canonical name cannot
        // be confused for one another.
        let other = [9u8; 16];
        let enr = GraphEnrichment {
            entities: vec![
                EnrichedEntity {
                    id: priya_id(),
                    name: Some("Priya".into()),
                    type_qname: "brain:person".into(),
                },
                EnrichedEntity {
                    id: other,
                    name: Some("Acme".into()),
                    type_qname: "brain:organization".into(),
                },
            ],
            statements: vec![EnrichedStatement {
                id: [4u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "works_at".into(),
                object_label: Some("Acme".into()),
                object_entity_id: Some(other),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        };
        let graph = enrichment_to_graph(Some(enr));
        assert_eq!(graph.edges[0].target, other);
        assert!(
            graph.nodes.iter().all(|n| n.kind != "literal"),
            "an entity object must not synthesize a literal node"
        );
    }

    #[test]
    fn an_entity_object_missing_from_the_enrichment_still_renders() {
        // The edge must not be left dangling for `prune_dangling_edges` to
        // sweep away — a rendering gap must never delete a stored statement.
        let absent = [7u8; 16];
        let enr = GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: priya_id(),
                name: Some("Priya".into()),
                type_qname: "brain:person".into(),
            }],
            statements: vec![EnrichedStatement {
                id: [5u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "works_at".into(),
                object_label: Some("Offstage Ltd".into()),
                object_entity_id: Some(absent),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        };
        let graph = enrichment_to_graph(Some(enr));
        assert_eq!(graph.edges.len(), 1);
        let target = graph
            .nodes
            .iter()
            .find(|n| n.id == absent)
            .expect("a node must be minted for the off-enrichment entity");
        assert_eq!(target.kind, "entity");
        assert_eq!(target.name.as_deref(), Some("Offstage Ltd"));
    }

    #[test]
    fn literal_statement_object_renders_as_literal_node() {
        let graph = enrichment_to_graph(Some(literal_object_enrichment()));

        let literal_node = graph
            .nodes
            .iter()
            .find(|n| n.kind == "literal")
            .expect("a literal node must be synthesized for the literal-object statement");
        assert_eq!(literal_node.name.as_deref(), Some("blue"));
        assert_eq!(literal_node.type_qname, "");
        assert_ne!(
            literal_node.id, [0u8; 16],
            "must not be the zero placeholder"
        );

        let edge = &graph.edges[0];
        assert_eq!(edge.kind, "statement");
        assert_eq!(edge.source, priya_id());
        assert_eq!(
            edge.target, literal_node.id,
            "edge target must point at the synthetic literal node, not the zero id"
        );
        assert_eq!(
            graph.nodes.len(),
            2,
            "one entity node plus one literal node"
        );
    }

    #[test]
    fn literal_node_id_is_deterministic() {
        let first = enrichment_to_graph(Some(literal_object_enrichment()));
        let second = enrichment_to_graph(Some(literal_object_enrichment()));
        let id_of = |g: &EncodeStageGraph| {
            g.nodes
                .iter()
                .find(|n| n.kind == "literal")
                .expect("literal node")
                .id
        };
        assert_eq!(
            id_of(&first),
            id_of(&second),
            "the same fact rendered twice must synthesize the same literal node id"
        );
    }

    #[test]
    fn repeated_literal_value_dedupes_to_one_node() {
        let mut enr = literal_object_enrichment();
        enr.statements.push(enr.statements[0].clone());
        let graph = enrichment_to_graph(Some(enr));

        let literal_nodes: Vec<_> = graph.nodes.iter().filter(|n| n.kind == "literal").collect();
        assert_eq!(
            literal_nodes.len(),
            1,
            "duplicate literal facts dedupe to one node"
        );
        assert_eq!(
            graph.edges.len(),
            2,
            "both statement edges are still emitted"
        );
        assert_eq!(graph.edges[0].target, graph.edges[1].target);
    }

    #[test]
    fn entity_statement_object_resolves_to_real_entity_node() {
        // A value object that DOES have a same-named entity (the "senior
        // engineer" role case) resolves to that entity, not a fresh literal.
        let enr = GraphEnrichment {
            entities: vec![
                EnrichedEntity {
                    id: priya_id(),
                    name: Some("Priya".into()),
                    type_qname: "brain:person".into(),
                },
                EnrichedEntity {
                    id: [3u8; 16],
                    name: Some("senior engineer".into()),
                    type_qname: "brain:role".into(),
                },
            ],
            statements: vec![EnrichedStatement {
                // This fixture models an ENTITY object, so it carries that
                // object's id. Leaving it `None` would describe a literal.
                object_entity_id: Some([3u8; 16]),
                id: [2u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "role".into(),
                object_label: Some("senior engineer".into()),
                confidence: 0.95,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        };
        let graph = enrichment_to_graph(Some(enr));

        assert!(
            graph.nodes.iter().all(|n| n.kind != "literal"),
            "an entity-object statement must not synthesize a literal node"
        );
        assert_eq!(graph.edges[0].target, [3u8; 16]);
        assert_eq!(graph.nodes.len(), 2, "no duplicate node minted");
    }

    #[test]
    fn relation_with_unresolved_endpoint_is_skipped_never_nil() {
        // "Northwind" is mentioned; the relation's other endpoint (e.g. the
        // space self-entity, written by ANOTHER memory) is not a node here.
        let enr = GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: [4u8; 16],
                name: Some("Northwind".into()),
                type_qname: "Organization".into(),
            }],
            statements: vec![EnrichedStatement {
                object_entity_id: None,
                id: [5u8; 16],
                subject_name: Some("someone beyond the entity cap".into()),
                predicate: "brain:role".into(),
                object_label: Some("lead".into()),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: vec![
                EnrichedRelation {
                    from_name: Some("space:da6ce18abcb75e7bacc022e44956b287".into()),
                    predicate: "brain:works_at".into(),
                    to_name: Some("Northwind".into()),
                    polarity: Polarity::Affirmed,
                    modality: Modality::Actual,
                },
                EnrichedRelation {
                    from_name: Some("Northwind".into()),
                    predicate: "brain:joined".into(),
                    to_name: Some("Nobody Mentioned".into()),
                    polarity: Polarity::Affirmed,
                    modality: Modality::Actual,
                },
            ],
        };
        let (graph, unresolved) = enrichment_to_graph_counted(Some(enr));
        assert_eq!(unresolved, 3, "two relations + one statement skipped");
        assert!(graph.edges.is_empty(), "{:?}", graph.edges);
        assert!(
            graph
                .edges
                .iter()
                .all(|e| e.source != [0u8; 16] && e.target != [0u8; 16]),
            "no edge may point at the nil id"
        );
    }

    #[test]
    fn relation_with_both_endpoints_mentioned_is_kept() {
        let enr = GraphEnrichment {
            entities: vec![
                EnrichedEntity {
                    id: priya_id(),
                    name: Some("Priya".into()),
                    type_qname: "brain:person".into(),
                },
                EnrichedEntity {
                    id: [4u8; 16],
                    name: Some("Northwind".into()),
                    type_qname: "Organization".into(),
                },
            ],
            statements: Vec::new(),
            relations: vec![EnrichedRelation {
                from_name: Some("Priya".into()),
                predicate: "brain:works_at".into(),
                to_name: Some("Northwind".into()),
                polarity: Polarity::Denied,
                modality: Modality::Actual,
            }],
        };
        let (graph, unresolved) = enrichment_to_graph_counted(Some(enr));
        assert_eq!(unresolved, 0);
        assert_eq!(graph.edges.len(), 1);
        assert_eq!(graph.edges[0].source, priya_id());
        assert_eq!(graph.edges[0].target, [4u8; 16]);
        assert_eq!(graph.edges[0].polarity, Some(Polarity::Denied));
        assert_eq!(graph.edges[0].modality, Some(Modality::Actual));
    }

    #[test]
    fn merge_edge_links_no_op_on_empty_links() {
        let (_dir, db) = open_db();
        let mid = [8u8; 16];
        merge_edge_links(&db, MemoryId::from_be_bytes(mid), "similar_to", &[]).unwrap();
        // No `MEMORY_ARTIFACTS` write txn was ever opened for an empty link
        // set, so the table itself doesn't exist yet — distinct from "table
        // exists but bundle absent" (which `read_bundle` would return `None`
        // for). Both mean "nothing was written," which is the contract here.
        let rtxn = db.read_txn().unwrap();
        assert!(
            rtxn.open_table(MEMORY_ARTIFACTS_TABLE).is_err(),
            "empty link set must not create the artifacts table"
        );
    }

    /// A bundle must never keep an edge naming a node it does not hold.
    ///
    /// Captured from a real corpus: MEMORY_INSPECT served
    /// `00000000-…-000000000000 -brain:works_at-> Priya Sharma`. The relation
    /// itself was intact in the typed-graph tables; only this snapshot was
    /// wrong, and no reader could render it.
    #[test]
    fn dangling_edges_are_dropped_when_the_bundle_is_written() {
        let (_dir, db) = open_db();
        let id = [9u8; 16];
        let priya = [1u8; 16];
        let updates = [2u8; 16];
        let nil = [0u8; 16];

        let node = |i: [u8; 16], name: &str| EncodeGraphNode {
            id: i,
            name: Some(name.to_string()),
            kind: "entity".to_string(),
            type_qname: String::new(),
        };
        let edge = |s: [u8; 16], t: [u8; 16], p: &str| EncodeGraphEdge {
            source: s,
            target: t,
            predicate: p.to_string(),
            kind: "relation".to_string(),
            confidence: 1.0,
            polarity: Some(Polarity::Affirmed),
            modality: Some(Modality::Actual),
            event_at_unix_nanos: None,
        };

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.graph = Some(EncodeStageGraph {
                nodes: vec![node(priya, "Priya Sharma"), node(updates, "async updates")],
                edges: vec![
                    edge(priya, updates, "brain:prefers"),
                    edge(priya, nil, "brain:works_at"),
                    edge(nil, priya, "example:managed_by"),
                ],
            });
        })
        .unwrap();
        wtxn.commit().unwrap();

        let g = read_bundle(&db, id).unwrap().graph.unwrap();
        assert_eq!(
            g.edges
                .iter()
                .map(|e| e.predicate.as_str())
                .collect::<Vec<_>>(),
            vec!["brain:prefers"],
            "only the edge whose endpoints are both nodes survives"
        );
        // The nodes are untouched: pruning is about edges, not about
        // forgetting what the memory mentioned.
        assert_eq!(g.nodes.len(), 2);
    }

    /// The repair is retroactive: a bundle written before the invariant
    /// existed is cleaned the next time anything touches it, which is what
    /// makes this fix reach memories nobody will ever re-extract.
    #[test]
    fn an_already_stale_bundle_is_repaired_by_an_unrelated_write() {
        let (_dir, db) = open_db();
        let id = [11u8; 16];
        let a = [3u8; 16];
        let nil = [0u8; 16];

        // Simulate the old writer: put a dangling edge in directly. The row
        // names no subject, so the bundle's legal variant is the unattributed
        // one — which is what makes writing it straight into the table a
        // faithful stand-in for a producer that predates the seal.
        let wtxn = db.write_txn().unwrap();
        seed_row(&wtxn, id, None);
        let keying = keying_for(&wtxn, id);
        {
            let mut table = wtxn.open_table(MEMORY_ARTIFACTS_TABLE).unwrap();
            let bundle = EncodeStageArtifact {
                graph: Some(EncodeStageGraph {
                    nodes: vec![EncodeGraphNode {
                        id: a,
                        name: Some("A".into()),
                        kind: "entity".into(),
                        type_qname: String::new(),
                    }],
                    edges: vec![EncodeGraphEdge {
                        source: a,
                        target: nil,
                        predicate: "brain:works_at".into(),
                        kind: "relation".into(),
                        confidence: 1.0,
                        polarity: Some(Polarity::Affirmed),
                        modality: Some(Modality::Actual),
                        event_at_unix_nanos: None,
                    }],
                }),
                ..Default::default()
            };
            let json = serde_json::to_string(&bundle).unwrap();
            // The row names no subject, so the bundle seals under the
            // space-level payload key. Written through `seal` rather than as
            // a plaintext value, because there is no plaintext variant.
            table
                .insert(
                    &id,
                    brain_metadata::tables::memory_payload::seal(
                        Some(&fixture_keys()),
                        &keying,
                        brain_metadata::MemoryPayloadClass::Artifacts,
                        json.as_bytes(),
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        wtxn.commit().unwrap();
        assert_eq!(read_bundle(&db, id).unwrap().graph.unwrap().edges.len(), 1);

        // Any later write — here one that only sets keyword terms — repairs it.
        let wtxn = db.write_txn().unwrap();
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.keyword_fields = vec![EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: vec!["a".into()],
            }];
        })
        .unwrap();
        wtxn.commit().unwrap();

        let after = read_bundle(&db, id).unwrap();
        assert!(after.graph.unwrap().edges.is_empty(), "stale edge pruned");
        assert_eq!(after.keyword_fields.len(), 1, "the actual write landed");
    }

    #[test]
    fn a_bundle_with_no_graph_is_left_alone() {
        let (_dir, db) = open_db();
        let id = [13u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.keyword_fields = vec![EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: vec!["q".into()],
            }];
        })
        .unwrap();
        wtxn.commit().unwrap();
        assert!(read_bundle(&db, id).unwrap().graph.is_none());
    }

    // ── stale-graph detection (the extractor's merge gate) ──────────────

    fn edge_of_kind(kind: &str) -> EncodeGraphEdge {
        EncodeGraphEdge {
            source: [1u8; 16],
            target: [2u8; 16],
            predicate: "brain:prefers".to_string(),
            kind: kind.to_string(),
            confidence: 1.0,
            polarity: (kind == "relation").then_some(Polarity::Affirmed),
            modality: (kind == "relation").then_some(Modality::Actual),
            event_at_unix_nanos: None,
        }
    }

    /// The two endpoints `edge_of_kind` references. They must be present:
    /// `merge_memory_artifact` prunes edges whose endpoints aren't nodes, so
    /// a fixture that omits them stores an empty edge list and every
    /// assertion below would pass or fail for the wrong reason.
    fn edge_endpoints() -> Vec<EncodeGraphNode> {
        [[1u8; 16], [2u8; 16]]
            .into_iter()
            .map(|id| EncodeGraphNode {
                id,
                name: Some("n".to_string()),
                kind: "entity".to_string(),
                type_qname: String::new(),
            })
            .collect()
    }

    #[test]
    fn no_bundle_means_nothing_stale_to_clear() {
        let (_dir, db) = open_db();
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes([3u8; 16])
        ));
    }

    #[test]
    fn a_bundle_with_no_graph_holds_nothing_stale() {
        let (_dir, db) = open_db();
        let id = [4u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            sync_record(id, 1, 0.5, 100, None, 1, 4),
            vec![],
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes(id)
        ));
    }

    #[test]
    fn statement_and_relation_edges_are_the_extractor_owned_ones() {
        for kind in EXTRACTOR_EDGE_KINDS {
            let (_dir, db) = open_db();
            let id = [5u8; 16];
            let wtxn = db.write_txn().unwrap();
            seed_sealed_row(&wtxn, id);
            merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
                b.graph = Some(EncodeStageGraph {
                    nodes: edge_endpoints(),
                    edges: vec![edge_of_kind(kind)],
                });
            })
            .unwrap();
            wtxn.commit().unwrap();
            assert!(
                artifact_holds_extractor_graph(&db, MemoryId::from_be_bytes(id)),
                "{kind} edges must count as extractor-owned"
            );
        }
    }

    #[test]
    fn memory_to_memory_edges_are_not_stale_extraction() {
        // `similar_to` / `followed_by` are written by the auto-edge and
        // temporal workers, not the extractor. A memory carrying only those
        // has nothing for a re-extraction to clear, so the gate must still
        // skip the write txn — otherwise every derived-edge memory pays for
        // a no-op merge on every failed extraction cycle.
        let (_dir, db) = open_db();
        let id = [6u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.graph = Some(EncodeStageGraph {
                nodes: edge_endpoints(),
                edges: vec![edge_of_kind("similar_to"), edge_of_kind("followed_by")],
            });
        })
        .unwrap();
        wtxn.commit().unwrap();
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes(id)
        ));
    }

    #[test]
    fn an_empty_merge_clears_stale_extractor_edges_but_keeps_derived_ones() {
        // The behaviour the gate fix depends on: re-merging with an empty
        // committed graph removes the extractor's edges and leaves the
        // memory↔memory edges alone.
        let (_dir, db) = open_db();
        let id = [8u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.graph = Some(EncodeStageGraph {
                nodes: edge_endpoints(),
                edges: vec![
                    edge_of_kind("statement"),
                    edge_of_kind("relation"),
                    edge_of_kind("similar_to"),
                ],
            });
        })
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            let existing = b.graph.take().unwrap_or_default();
            b.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                vec![],
                vec![],
            ));
        })
        .unwrap();
        wtxn.commit().unwrap();

        let g = read_bundle(&db, id).unwrap().graph.unwrap();
        let kinds: Vec<&str> = g.edges.iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds, vec!["similar_to"]);
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes(id)
        ));
    }

    #[test]
    fn artifact_errors_preserve_fault_kind_and_context() {
        let cases = [
            (
                ArtifactError::Storage {
                    context: "artifact read",
                    source: redb::StorageError::Corrupted("x".into()),
                },
                StorageFault::Corrupted,
            ),
            (
                ArtifactError::Storage {
                    context: "vector write",
                    source: redb::StorageError::ValueTooLarge(1 << 32),
                },
                StorageFault::ValueTooLarge,
            ),
            (
                ArtifactError::Table {
                    context: "open memory_artifacts",
                    source: redb::TableError::TableDoesNotExist("T".into()),
                },
                StorageFault::Misuse,
            ),
            (
                ArtifactError::Storage {
                    context: "artifact remove",
                    source: redb::StorageError::DatabaseClosed,
                },
                StorageFault::ReopenRequired(MetadataReopenCause::DatabaseClosed),
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.storage_fault(), expected);
        }

        let serialize = ArtifactError::Serialize {
            context: "artifact serialize",
            source: serde_json::from_str::<String>("{").unwrap_err(),
        };
        assert_eq!(serialize.storage_fault(), StorageFault::Misuse);
        assert!(serialize.to_string().contains("artifact serialize"));

        let enrichment = ArtifactError::Enrichment("reader failed".into());
        assert_eq!(enrichment.storage_fault(), StorageFault::Transient);
    }
}
