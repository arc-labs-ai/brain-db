//! Applying one prepared assertion set inside the owner's write transaction: the
//! entities, statements, edges and classes its facts project, each with the validity
//! the fact states.

use std::collections::{BTreeMap, HashMap, HashSet};

use brain_core::derivation_order::OriginKey;
use brain_core::derivation_timing::ClaimRefusal;
use brain_core::nodes::assertion_derivation::{AdmissionDisposition, AssertionId, StageState};
use brain_core::nodes::relation::{GenericRelationSlot, OpenRelationLabel, RelationQualification};
use brain_core::nodes::statement::{CanonicalFact, EvidenceSpan};
use brain_core::nodes::{
    AssertionKind, AssertionTimeBound, AssertionTimeBounds, EventContribution, EventId,
    EventRecord, EventSourceKey, EventTime, EventTimes, IngestedAt, MentionParticipant,
    OccurrenceMention, OccurrenceStanding, Polarity as AssertionPolarity, PredicateResolution,
    ReferenceTime, UnresolvedEventTimeReason,
};
use brain_core::truth::{ClaimModality, Polarity, WriterChannel};
use brain_core::{
    EntityId, ExtractorId, MemoryId, PredicateId, Relation, RelationId, Statement, StatementId,
    StatementKind, StatementObject, SubjectRef, TombstoneReason,
};
use brain_storage::wal::Lsn;
use redb::{ReadableTable, WriteTransaction};

use crate::assertion_ports::OwnerRefusal;
use crate::entity::descriptions::describe_entity;
use crate::entity::duplicates::{
    merge_proposal_put, propose_reference_merges, propose_short_form_merges, MergeProposal,
    ProposalRule, SCORE_SCALE,
};
use crate::entity::key_words::{description_tag, keep_words, StatedBy, Words};
use crate::entity::merge::{confirm_open_entity, open_entity, settle_arrivals, EntityMergeOpError};
use crate::entity::ops::{
    entity_identity_get_inside_wtxn, entity_mark_source_agent, entity_mention_record_ordered,
    entity_record_kind_evidence, entity_record_resolved_alias, put_assertion_entity_ordered,
    put_kind_qualified_entity, put_open_entity_ordered, put_speaker_group_ordered, EntityOpError,
    MentionOrder, MentionWrite,
};
use crate::entity::rotation::TagSnapshot;
use crate::open_reference::OpenReferenceKey;
use crate::relation::ops::relation_create_ordered;
use crate::relation::types::relation_type_intern_or_get;
use crate::relation::RelationOrder;
use crate::space_assertion::{AssertionProjection, SpaceAssertionTable};
use crate::space_forget_cascade::{
    withdraw_origin_order, withdraw_origin_votes, AssertionMentionWrites,
    AssertionProjectionSource, RelationWithdrawal, StatementWithdrawal,
};
use crate::space_history::HistoryChange;
use crate::space_schema::{SchemaRebuildState, SchemaTicketOutcome};
use crate::space_settlement::memory_resolution::{self, MemoryResolution};
use crate::statement::{pack_evidence_ids, StatementOpError};
use crate::tables::entity::{EntityStanding, KeyWordsUse, OpenIdentity};
use crate::tables::entity_mention::{EntityKeys, MentionPayload};
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::relation::RelationAttribution;
use crate::tables::scope::{DeclScope, RowScope};
use crate::tables::statement::OpenStatementRows;
use crate::StatementWriteTransaction;

use super::assertion_projection::{
    decode_assertion_effects, value_is_cited_time, ClassEffect, MentionEffect, OpenKeyWords,
    ProjectedPredicate, ProjectedRelation, ReplayAssertionEffects,
};
use super::edge_ends::EdgeEnds;
use super::{
    assertion_projection, citation_text_error, documents, entity_name, hype, live_entity_in,
    memory_links, open_source_text, record_relation_supersession, relation_request, restatement,
    schema_rebuild_error, source_str, statement_objects, table_error, AssertionPredecessor,
    CommittedObject, DerivationHistory, DerivedDocumentPath, DerivedSearchDocument, GraphRows,
    RecordedAssertionSet, SpaceDerivation, SpaceDerivationCorruption, SpaceDerivationError,
    SpaceDerivationInvalid, SpaceStatementDocument, ASSERTION_LIMITS,
};
use own_ends::OwnEnds;
use stating_party::StatingParties;

mod literal_statement;
mod own_ends;
mod stating_party;

pub const ASSERTION_WRITER: WriterChannel = WriterChannel::first_party(0);

pub fn apply_prepared_assertion_set(
    txn: &StatementWriteTransaction,
    derivation: &SpaceDerivation,
    set: &RecordedAssertionSet,
    keys: &dyn EntityKeys,
    lsn: Lsn,
    predecessor: AssertionPredecessor,
) -> Result<GraphRows, SpaceDerivationError> {
    let AssertionPredecessor {
        source,
        previous,
        ticket,
        times,
    } = predecessor;
    let scope = derivation.scope();
    let generation = txn.tag_generation(scope).map_err(EntityOpError::from)?;
    let memory = set.rows.key().memory_id();
    let source_bytes = open_source_text(txn, keys, memory)?.ok_or(OwnerRefusal::SourceNotActive)?;
    let text = source_str(&source_bytes)?;
    let source_context = source
        .open_source_context(Some(keys), text)
        .map_err(citation_text_error)?;
    let derived = brain_core::nodes::derivation_text(text, source_context.as_ref());
    let text: &str = &derived;
    let tier = source
        .tier()
        .map_err(|_| StatementOpError::InvalidArgument("assertion memory tier is unreadable"))?;
    let effects = decode_assertion_effects(&set.rows, &set.effects, ASSERTION_LIMITS.max_bytes)?;
    let at = derivation.at_unix_nanos();
    let origin = derivation.stamp().origin();
    let mut claims = 0u32;
    let mut edge_ordinal = 0u32;
    let mut rows = GraphRows::default();
    let projections = AssertionProjectionSource::new(scope, memory);
    AssertionProjection::remove_for_source(txn, memory)?;
    let source_claims = restatement::SourceClaims::load(txn, scope, memory, &source)?;
    if let Some(previous) = &previous {
        // The previous set leaves write order with its evidence: its kind
        // votes now, while its citations still name their entities, and its
        // claims and relations once its evidence is withdrawn.
        let previous_origin = OriginKey::new(previous.source_revision());
        if let Some(previous_origin) = previous_origin {
            withdraw_origin_votes(txn, scope, memory, previous_origin)?;
        }
        let mut facts = HashSet::new();
        for row in previous.rows() {
            if row.assertion().nested() {
                continue;
            }
            // A retracted fact already withdrew its assertion's document
            // with everything else the assertion projected.
            let document = match documents::withdraw_document(
                txn,
                derivation.identity,
                scope,
                memory,
                assertion_document_id(row.id()),
                derivation.subject,
                keys,
            ) {
                Ok(document) => document,
                Err(SpaceDerivationError::Corruption(
                    SpaceDerivationCorruption::MissingProjection,
                )) => continue,
                Err(error) => return Err(error),
            };
            for &fact in document.facts() {
                if !facts.insert(fact) {
                    continue;
                }
                let withdrawal = projections.withdraw_statement(txn, fact, ASSERTION_WRITER, at)?;
                if matches!(withdrawal, StatementWithdrawal::Retired(_)) {
                    rows.retracted.push(fact);
                    rows.counts.retracted += 1;
                    rows.objects
                        .push(CommittedObject::StatementRetracted { id: fact });
                }
                rows.previous.facts.push((fact, withdrawal));
            }
        }
        let withdrawal = projections.withdraw(txn, at)?;
        rows.previous.relations = withdrawal.relations;
        rows.previous.entities = withdrawal.entities;
        if let Some(previous_origin) = previous_origin {
            let ordered = withdraw_origin_order(
                txn,
                scope,
                memory,
                previous_origin,
                TombstoneReason::ExtractorRetraction,
                at,
            )?;
            for before in ordered.statements_retired {
                let fact = StatementId::from_bytes(before.id);
                rows.retracted.push(fact);
                rows.counts.retracted += 1;
                rows.objects
                    .push(CommittedObject::StatementRetracted { id: fact });
                rows.previous
                    .facts
                    .push((fact, StatementWithdrawal::Retired(before)));
            }
            rows.previous.relations.extend(
                ordered
                    .relations_tombstoned
                    .into_iter()
                    .map(RelationWithdrawal::Tombstoned),
            );
        }
    }
    let mut ownership = AssertionMentionWrites::new(projections);
    let mut entities = HashSet::new();
    let writer = ASSERTION_WRITER;
    let extractor = ExtractorId::from(0_u32);
    if let StageState::Completed(receipt) = set.rows.receipt().admit() {
        rows.counts.dropped = receipt
            .outcomes()
            .iter()
            .filter(|row| matches!(row.disposition, AdmissionDisposition::Dropped(_)))
            .count() as u32;
    }
    // A new entity's creation spelling sorts before its aliases in the same
    // publication. Sightings order spellings by accepted write and claim ordinal.
    let mut created_here = HashSet::new();
    // Keys a confirmed entity came to hold in this publication: the open
    // entities waiting under them are settled before it commits, once its
    // rows are written.
    let arrivals = std::cell::RefCell::new(Vec::<OpenReferenceKey>::new());
    let name_arrival = |spelling: &str| -> Result<(), SpaceDerivationError> {
        if let Some(key) =
            OpenReferenceKey::name(keys, generation, spelling).map_err(EntityOpError::from)?
        {
            arrivals.borrow_mut().push(key);
        }
        Ok(())
    };
    let sighted = |ordinal: u32| MentionOrder::Origin {
        written_at_unix_nanos: source.ingested_at,
        claim: origin.claim(ordinal),
    };
    // A mention the memory makes (`mentioned`) links the memory to the
    // entity; a declared actor's mention only names the entity.
    let mut write_mention = |rows: &mut GraphRows, mention: &MentionEffect<'_>, mentioned: bool| {
        ownership.before_mention(txn, mention.entity)?;
        let mention_write = |spelling: &str| MentionWrite {
            subject: derivation.subject,
            session: derivation.session,
            memory_id: memory,
            recorded_at_unix_nanos: at,
            payload: MentionPayload::named(spelling.to_owned()),
        };
        let other_spelling = |entity: EntityId, spelling: &str, created: &HashSet<EntityId>| {
            (
                mention_write(spelling),
                sighted(u32::from(created.contains(&entity))),
            )
        };
        if let Some(creation) = &mention.creation {
            let first_here = created_here.insert(mention.entity);
            let mention_spelling = mention_write(&creation.spelling);
            let opening = creation.opening.as_ref().map(|opening| match &opening.key {
                OpenKeyWords::Name(name) => (OpenIdentity::Named, name.as_str(), None),
                OpenKeyWords::Description { words, anchor } => {
                    (OpenIdentity::Described, words.as_str(), *anchor)
                }
            });
            let created = match (&creation.qualified_by, opening, &creation.group) {
                (_, _, Some(group)) => put_speaker_group_ordered(
                    txn,
                    keys,
                    scope,
                    mention.entity,
                    group.speaker,
                    group.description.as_deref(),
                    creation.kind.as_ref(),
                    &mention_spelling,
                    sighted(0),
                ),
                (_, Some((identity, key_words, anchor)), None) => put_open_entity_ordered(
                    txn,
                    keys,
                    scope,
                    mention.entity,
                    identity,
                    key_words,
                    anchor,
                    &mention_spelling,
                    sighted(0),
                ),
                (Some(kind), None, None) => put_kind_qualified_entity(
                    txn,
                    keys,
                    scope,
                    mention.entity,
                    creation.entity_type,
                    kind,
                    &mention_spelling,
                    sighted(0),
                ),
                (None, None, None) => put_assertion_entity_ordered(
                    txn,
                    keys,
                    scope,
                    mention.entity,
                    creation.entity_type,
                    creation.kind.as_ref(),
                    &mention_spelling,
                    sighted(0),
                ),
            };
            let stated = StatedBy {
                memory,
                subject: derivation.subject,
            };
            match created {
                Ok(()) => {
                    if creation.source_agent {
                        entity_mark_source_agent(txn, mention.entity)?;
                    }
                    match &creation.opening {
                        // The open entity waits under its key, its words
                        // kept sealed for re-keying, and the space counts
                        // the reference open.
                        Some(opening) => {
                            let key = match &opening.key {
                                OpenKeyWords::Name(name) => {
                                    let key = OpenReferenceKey::name(keys, generation, name)
                                        .map_err(EntityOpError::from)?
                                        .ok_or(EntityOpError::MentionIndexCorrupt)?;
                                    keep_words(
                                        txn,
                                        keys,
                                        scope,
                                        mention.entity,
                                        KeyWordsUse::NameKey,
                                        key.tag(),
                                        Words {
                                            text: name,
                                            anchor: None,
                                            shape: None,
                                        },
                                        stated,
                                    )?;
                                    key
                                }
                                OpenKeyWords::Description { words, anchor } => describe_entity(
                                    txn,
                                    keys,
                                    scope,
                                    mention.entity,
                                    words,
                                    *anchor,
                                    stated,
                                )?
                                .map(|(key, _)| key)
                                .ok_or(EntityOpError::MentionIndexCorrupt)?,
                            };
                            open_entity(
                                txn,
                                scope,
                                mention.entity,
                                &[key],
                                &opening.ambiguous_with,
                                at,
                            )
                            .map_err(late_error)?;
                        }
                        // A speaker's group is identified by its speaker and
                        // description, never by its words: it arrives under
                        // the description it holds for its speaker alone.
                        None if creation.group.is_some() => {
                            if let Some(group) = &creation.group {
                                if let Some(description) = &group.description {
                                    if let Some(key) = OpenReferenceKey::anchored_description(
                                        keys,
                                        generation,
                                        description,
                                        Some(group.speaker),
                                    )
                                    .map_err(EntityOpError::from)?
                                    {
                                        arrivals.borrow_mut().push(key);
                                    }
                                }
                            }
                        }
                        None => {
                            name_arrival(&creation.spelling)?;
                            if creation.spelling != mention.text {
                                name_arrival(&mention.text)?;
                            }
                        }
                    }
                    rows.objects.push(CommittedObject::EntityCreated {
                        id: mention.entity,
                        entity_type: creation.entity_type,
                        name: creation.spelling.clone(),
                    });
                    if !mentioned {
                        rows.actors.push(mention.entity);
                    }
                }
                // Another memory's derivation created the same entity
                // first: this memory's spelling and kind count as they would
                // had it found the entity in place.
                Err(EntityOpError::DuplicateNameTag { existing, .. })
                    if existing == mention.entity && live_entity_in(txn, scope, existing)? =>
                {
                    let kind = creation.qualified_by.as_ref().or(creation.kind.as_ref());
                    if let (true, Some(kind)) = (first_here, kind) {
                        entity_record_kind_evidence(txn, existing, kind, Some((origin, memory)))?;
                    }
                    entity_mention_record_ordered(
                        txn,
                        keys,
                        existing,
                        &mention_spelling,
                        sighted(0),
                    )?;
                }
                Err(error) => return Err(error.into()),
            }
            for &candidate in &creation.candidates {
                merge_proposal_put(
                    txn,
                    mention.entity,
                    MergeProposal {
                        candidate,
                        score: SCORE_SCALE,
                        rule: ProposalRule::Extraction,
                        at_unix_nanos: at,
                    },
                )
                .map_err(EntityOpError::from)?;
            }
            if creation.spelling != mention.text {
                let (other, order) = other_spelling(mention.entity, &mention.text, &created_here);
                entity_mention_record_ordered(txn, keys, mention.entity, &other, order)?;
            }
        } else {
            if !live_entity_in(txn, scope, mention.entity)? {
                return Err(SpaceDerivationError::EntityNotFound(mention.entity));
            }
            if let Some(kind) = &mention.kind {
                entity_record_kind_evidence(txn, mention.entity, kind, Some((origin, memory)))?;
            }
            if mention.source_agent {
                entity_mark_source_agent(txn, mention.entity)?;
            }
            // Typed evidence naming an open entity confirms it before its
            // spelling is recorded, so the spelling names it from now on.
            if mention.confirms {
                confirm_open_entity(txn, scope, mention.entity, at).map_err(late_error)?;
                name_arrival(&mention.text)?;
            }
            let (other, order) = other_spelling(mention.entity, &mention.text, &created_here);
            entity_mention_record_ordered(txn, keys, mention.entity, &other, order)?;
        }
        // Words this memory cites for the entity that name another entity,
        // or that an earlier memory cited for another entity while they name
        // this one, are left for review.
        if let assertion_projection::MentionCitation::Span(span) = mention.provenance {
            if let Ok(cited) = span.slice(text) {
                propose_reference_merges(txn, keys, mention.entity, cited, at)?;
                literal_statement::promote(txn, scope, keys, mention.entity, cited, at)?;
            }
        }
        if !mentioned {
            return Ok(());
        }
        if entities.insert(mention.entity) {
            ownership.link_mention(txn, mention.entity, at)?;
            rows.entities.push(mention.entity);
            rows.counts.entities += 1;
        }
        rows.counts.mentions += 1;
        Ok::<(), SpaceDerivationError>(())
    };
    let mut aliases = Vec::new();
    let open_vocabulary = OpenVocabulary;
    let holds = crate::sets::HoldsPredicate::resolve_for_write(txn)?.map(|holds| holds.id());
    let mut holding_range = None;
    let dated_starts = DatedStarts::of(&effects.assertions, &times);
    let stated_ends = StatedEnds::of(&effects.assertions, &times, &dated_starts);
    let own_ends = OwnEnds::of(&effects.assertions, &times, &dated_starts, text);
    let tellers: HashMap<u32, &brain_core::nodes::Assertion> = effects
        .assertions
        .iter()
        .map(|projected| (projected.row.id().ordinal(), projected.row.assertion()))
        .collect();
    // Each claim names the entity that stated it, among the voices this
    // memory binds.
    let mut stating = StatingParties::new(
        effects
            .assertions
            .iter()
            .flat_map(|projected| &projected.effects.mentions),
    );
    stating.bind(&effects.participants);
    let window = crate::space_occurrence::discourse_window(txn, memory)?;
    // Every mention is written in fact order before any fact projects: an
    // entity is created at its first mention, whichever fact uses it first.
    for projected in &effects.assertions {
        for mention in &projected.effects.mentions {
            write_mention(&mut rows, mention, true)?;
        }
    }
    tag_entity_classes(
        txn,
        scope,
        effects
            .assertions
            .iter()
            .flat_map(|projected| &projected.effects.classes),
        origin,
        at,
    )?;
    // A confirmed entity given a description holds it as a description key,
    // scoped to the entity holding it in the fact. An open entity keeps the
    // description's words and holds it once it is confirmed or merged into
    // a confirmed entity.
    let stated = StatedBy {
        memory,
        subject: derivation.subject,
    };
    for described in effects
        .assertions
        .iter()
        .flat_map(|projected| &projected.effects.descriptions)
    {
        let confirmed = entity_identity_get_inside_wtxn(txn, described.entity)?
            .is_some_and(|row| row.standing() == EntityStanding::Confirmed);
        if confirmed {
            if let Some((key, true)) = describe_entity(
                txn,
                keys,
                scope,
                described.entity,
                &described.description,
                described.anchor,
                stated,
            )? {
                arrivals.borrow_mut().push(key);
            }
            continue;
        }
        let Some(tag) = description_tag(keys, generation, &described.description, described.anchor)
            .map_err(SpaceDerivationError::Seal)?
        else {
            continue;
        };
        keep_words(
            txn,
            keys,
            scope,
            described.entity,
            KeyWordsUse::DescriptionKey,
            tag,
            Words {
                text: &described.description,
                anchor: described.anchor,
                shape: None,
            },
            stated,
        )?;
    }
    // A role kept as its words without a key is an unkeyed reference of
    // this publication, and a fact refused when composed, or refused at
    // admission as stating nothing, is a refused fact; both count for this
    // publication in place of the previous one's. Unkeyed references are
    // counted as admission bound them, so the count stays exact past the
    // receipt's listed rows.
    let unkeyed_references = effects.assertions.iter().fold(0_u32, |total, projected| {
        total.saturating_add(projected.effects.unkeyed_references)
    });
    let refused_at_admission = match set.rows.receipt().admit() {
        StageState::Completed(admit) => admit
            .outcomes()
            .iter()
            .filter(|row| {
                matches!(row.disposition, AdmissionDisposition::Dropped(reason) if reason.refuses_fact())
            })
            .count(),
        StageState::NotRun | StageState::Failed(_) => 0,
    };
    let resolution = match set.rows.receipt().compose() {
        StageState::Completed(compose) => MemoryResolution::new(
            unkeyed_references,
            count_u32(
                compose
                    .outcomes()
                    .iter()
                    .filter(|row| row.outcome.refusal().is_some())
                    .count()
                    .saturating_add(refused_at_admission),
            ),
        ),
        StageState::NotRun | StageState::Failed(_) => MemoryResolution::default(),
    };
    memory_resolution::publish(txn, scope, memory, resolution)
        .map_err(SpaceDerivationError::Settlement)?;
    // A memory's affirmations are applied before its denials, so a denial
    // meets the cell as the memory's own account leaves it: never a value the
    // same memory replaces in another of its facts.
    let mut edge_ends = EdgeEnds::default();
    let mut refused = [0_u32; ClaimRefusal::ALL.len()];
    let short_form_spans: Vec<(EntityId, brain_core::time::Span)> = effects
        .assertions
        .iter()
        .flat_map(|projected| &projected.effects.mentions)
        .filter_map(|mention| match mention.provenance {
            assertion_projection::MentionCitation::Span(span) => Some((mention.entity, span)),
            _ => None,
        })
        .collect();
    let mut assertions = effects.assertions;
    assertions.sort_by_key(|projected| {
        projected.row.assertion().polarity() == AssertionPolarity::Negative
    });
    for projected in assertions {
        let row = projected.row;
        let assertion = row.assertion();
        let search_document = projected.search_document();
        let effects = projected.effects;
        let id = row.id();
        let span = assertion.span();
        let first = EvidenceSpan::new(memory, text, span.start(), span.end())
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        aliases.extend(effects.aliases.into_owned());
        if let Some(check) = effects.refused {
            refused[check as usize] += 1;
        }
        rows.counts.claims_unbound += u32::from(effects.refused == Some(ClaimRefusal::Unbound));
        // Nested content projects only the claim of a self-report.
        if assertion.nested()
            && effects.statement.is_none()
            && effects.literal.is_none()
            && effects.edges.is_empty()
        {
            continue;
        }
        let resolved_time = times[&id.ordinal()];
        let reference = assertion.time().and_then(|time| {
            let basis = time.explanation()?.reference?;
            let reference = ReferenceTime::for_citation(
                source_context.as_ref(),
                IngestedAt::from_commit_clock(source.ingested_at),
                time.span().unwrap_or(span),
            )?;
            (basis == reference.basis()).then(|| reference.at().value())
        });
        let posting_time = crate::space_occurrence::EventPostingTime::with_reference(
            row,
            resolved_time,
            reference,
        )?;
        AssertionProjection::Occurrence(id).record(txn, memory, posting_time, at)?;
        let kind = assertion.kind();
        let property = states_open_property(assertion);
        // A told fact citing no time of its own is dated by its telling.
        let (dated_by, dated_time) = match effects.told_by.and_then(|teller| tellers.get(&teller)) {
            Some(&teller) if assertion.time().is_none_or(|time| time.span().is_none()) => {
                (teller, times[&teller.id()])
            }
            _ => (assertion, resolved_time),
        };
        let stated_by = stating.of_assertion(
            assertion,
            effects
                .told_by
                .and_then(|teller| tellers.get(&teller))
                .copied(),
            source_context.as_ref(),
        );
        let mut validity = FactValidity::of(
            assertion,
            dated_by,
            effects.statement.as_ref(),
            dated_time,
            effects.reference_unix_nanos,
            &dated_starts,
        );
        if let (true, None, Some(from), Some(statement)) = (
            property,
            validity.to,
            validity.from,
            effects.statement.as_ref(),
        ) {
            validity.to = StatedPiece::of(assertion, &statement.object)
                .and_then(|piece| stated_ends.continuation(&piece, from));
        }
        // A value this memory itself denies or reports a change away from
        // held until the memory's own end of it.
        if let (true, false, Some(piece)) = (
            property,
            assertion.nested(),
            effects
                .statement
                .as_ref()
                .and_then(|statement| StatedPiece::of(assertion, &statement.object)),
        ) {
            own_ends.close(&piece, cites_start(dated_by, dated_time), &mut validity);
        }
        // The canonical predicate the fact states, the one identity its
        // statement is filed under and its edges are keyed by.
        let canonical = if effects.statement.is_some()
            || effects.literal.is_some()
            || !effects.edges.is_empty()
        {
            open_vocabulary.canonical(txn, derivation, assertion, at)?
        } else {
            None
        };

        let mut fact_ids = Vec::new();
        let mut event_id = None;
        // The fact's own statement, then the one each co-subject files
        // beside it.
        let filed = effects
            .statement
            .into_iter()
            .chain(effects.shared)
            .chain(effects.roles);
        'statement: for (index, effect) in filed.enumerate() {
            let primary = index == 0;
            let statement_id = StatementId::from_bytes(match index {
                0 => projection_id(id, "brain:assertion-statement"),
                index => shared_projection_id(id, index),
            });
            let predicate_id = match effect.predicate {
                ProjectedPredicate::Declared(id) => id,
                ProjectedPredicate::Open | ProjectedPredicate::Property => {
                    canonical.ok_or(OwnerRefusal::EffectsMismatch)?
                }
            };
            if canonical != Some(predicate_id)
                || property != (effect.predicate == ProjectedPredicate::Property)
            {
                return Err(OwnerRefusal::EffectsMismatch.into());
            }
            if holds == Some(predicate_id)
                && violates_holding_range(
                    txn,
                    scope,
                    &mut holding_range,
                    effect.subject,
                    &effect.object,
                )?
            {
                record_holding_range_violation(memory, id.ordinal());
                continue 'statement;
            }
            let predicate_name = match effect.predicate {
                ProjectedPredicate::Declared(_) => None,
                ProjectedPredicate::Open => assertion
                    .predicate()
                    .map(|sense| sense.base_form().to_owned()),
                ProjectedPredicate::Property => assertion
                    .property()
                    .map(|property| property.name().to_owned()),
            };
            let predicate = {
                let predicates = txn.open_table(PREDICATES_TABLE)?;
                let row = predicates
                    .get(predicate_id.raw())?
                    .ok_or(OwnerRefusal::EffectsMismatch)?;
                row.value()
            };
            // A stated property value is a standing claim whatever verb stated
            // it: it holds from when it was stated until a later value of the
            // same property replaces it.
            let statement_kind =
                crate::tables::predicate::decode_kind_constraint(predicate.kind_constraint)
                    .unwrap_or(match kind {
                        AssertionKind::Event if !property => StatementKind::Event,
                        _ => StatementKind::Fact,
                    });
            let polarity = match assertion.polarity() {
                AssertionPolarity::Positive => Polarity::Affirmed,
                AssertionPolarity::Negative => Polarity::Denied,
            };
            let evidence = pack_evidence_ids(
                txn,
                scope,
                vec![memory],
                writer.source_group(),
                1.0,
                at,
                extractor,
            )?;
            let fact = CanonicalFact::new(
                effect.subject,
                predicate_id,
                effect.object.clone(),
                vec![first],
            )
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
            let mut statement = Statement::new_root(
                statement_id,
                statement_kind,
                SubjectRef::Entity(effect.subject),
                predicate_id,
                effect.object,
                polarity,
                tier,
                writer,
                1.0,
                evidence,
                extractor,
                at,
                1,
            );
            statement.asserted_by = derivation.subject;
            statement.stated_by = stated_by;
            statement.modality =
                ClaimModality::of(assertion.modality()).ok_or(OwnerRefusal::EffectsMismatch)?;
            statement.valid_from_unix_nanos = validity.from;
            statement.valid_to_unix_nanos = validity.to;
            statement.event_at_unix_nanos = validity.event_at;
            statement.occurred = occurred_time(dated_by, dated_time);
            if statement_kind == StatementKind::Event {
                statement.event_time = assertion.time().and_then(brain_core::StatedTime::of);
            }
            let ending = match &source_claims {
                None => txn.create_canonical_statement(
                    scope,
                    derivation.session,
                    &statement,
                    &fact,
                    keys,
                    next_claim(origin, &mut claims, at),
                )?,
                Some(claims) => {
                    let Some(restated) = claims.restated(&statement) else {
                        continue 'statement;
                    };
                    txn.restate_canonical_statement(scope, restated, &statement, &fact, keys, at)?
                }
            };
            let stored = ending.stored_id(statement.id);
            let shown_predicate = predicate_name
                .clone()
                .unwrap_or_else(|| predicate.name.clone());
            rows.objects.extend(statement_objects(
                &ending,
                stored,
                statement_kind,
                effect.subject,
                shown_predicate,
                assertion.polarity(),
            ));
            record_cell_ending(
                txn,
                scope,
                memory,
                stored,
                &ending,
                &mut rows.history,
                &mut rows.supersessions,
            )?;
            edge_ends.record(stored, &ending);
            fact_ids.push(stored);
            AssertionProjection::Statement(stored).record(txn, memory, posting_time, at)?;
            rows.statements.push(stored);
            rows.counts.statements += 1;
            if let Some((subject_name, object_text)) = SpaceStatementDocument::project_text(
                &statement,
                |entity| entity_name(txn, keys, entity),
                |entity| entity_name(txn, keys, entity),
            )? {
                rows.documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id: stored,
                    subject_name,
                    predicate_id: u64::from(predicate_id.raw()),
                    predicate_name: predicate_name.unwrap_or(predicate.name),
                    object_text,
                    kind: statement_kind,
                    confidence: 1.0,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: derivation.session.raw(),
                });
            }
            // A self-report's event is posted by the fact that tells it; one
            // event holds every participant of the fact.
            if primary
                && kind == AssertionKind::Event
                && !assertion.nested()
                && assertion.modality().is_asserted()
            {
                let event = EventId::from_source(
                    derivation.identity.generation(),
                    EventSourceKey::new(first, id.generation().get(), id.ordinal()),
                );
                let participants = crate::space_occurrence::event_participants(assertion);
                let telling = crate::space_occurrence::OccurrenceTelling::resolve(
                    txn,
                    scope,
                    &OccurrenceMention::new(
                        predicate_id,
                        memory,
                        participants.iter().map(|participant| MentionParticipant {
                            role: participant.role(),
                            entity: participant.entity(),
                            named: participant.is_named(),
                        }),
                        posting_time.stated_interval()?,
                        window.iter().copied(),
                        OccurrenceStanding::of(
                            assertion.polarity(),
                            assertion.modality(),
                            assertion.recurrence(),
                        ),
                    ),
                    event,
                    first,
                )?;
                let contributions = vec![EventContribution::new(
                    EventSourceKey::new(first, id.generation().get(), id.ordinal()),
                    writer.source_group(),
                    stored,
                )];
                let times = EventTimes::new(
                    EventTime::Unresolved {
                        reason: UnresolvedEventTimeReason::Absent,
                    },
                    source_context
                        .as_ref()
                        .and_then(|source| source.created_at_for(span))
                        .and_then(|time| instant_nanos(time.value())),
                    at,
                );
                let mut record = EventRecord::new(
                    telling.identity(),
                    None,
                    predicate_id,
                    times,
                    participants,
                    contributions,
                )
                .map_err(|_| SpaceDerivationInvalid::Event)?;
                if telling.possibly_restated() {
                    record = record.possibly_restated();
                }
                crate::space_occurrence::EventPosting::publish_assertion(
                    txn,
                    scope,
                    &record,
                    row,
                    posting_time,
                )?;
                event_id = Some(telling.identity().id());
            }
        }
        // A fact binding no entity files its statement about the words naming
        // its subject; a derived memory restates only its sources' claims.
        if let (Some(literal), None) = (effects.literal, &source_claims) {
            let stored = literal_statement::file(
                txn,
                keys,
                literal_statement::Filing {
                    scope,
                    session: derivation.session,
                    id: StatementId::from_bytes(projection_id(id, "brain:assertion-literal")),
                    predicate: canonical.ok_or(OwnerRefusal::EffectsMismatch)?,
                    kind: match kind {
                        AssertionKind::Event if !property => StatementKind::Event,
                        _ => StatementKind::Fact,
                    },
                    assertion,
                    evidence: pack_evidence_ids(
                        txn,
                        scope,
                        vec![memory],
                        writer.source_group(),
                        1.0,
                        at,
                        extractor,
                    )?,
                    citations: &[first],
                    tier,
                    writer,
                    asserted_by: derivation.subject,
                    stated_by,
                    validity: (validity.from, validity.to, validity.event_at),
                    occurred: occurred_time(dated_by, dated_time),
                    at,
                },
                literal,
            )?;
            fact_ids.push(stored.id);
            AssertionProjection::Statement(stored.id).record(txn, memory, posting_time, at)?;
            rows.statements.push(stored.id);
            rows.counts.statements += 1;
            rows.documents.push(SpaceStatementDocument {
                space: derivation.identity.space(),
                id: stored.id,
                subject_name: stored.subject_name,
                predicate_id: u64::from(stored.predicate.raw()),
                predicate_name: stored.predicate_name,
                object_text: stored.object_text,
                kind: stored.kind,
                confidence: 1.0,
                extracted_at_unix_ms: at / 1_000_000,
                session_id: derivation.session.raw(),
            });
        }
        // Each stated amount beside the fact's value holds as the value of
        // the property it measures, from when the fact holds.
        let amount_validity = FactValidity::standing(
            dated_by,
            true,
            validity_bounds(dated_time),
            effects.reference_unix_nanos,
        );
        for (index, amount) in effects.amounts.into_iter().enumerate() {
            let property = brain_core::nodes::StateProperty::new(
                &amount.property,
                brain_core::nodes::PropertyValues::One,
            )
            .map_err(|_| OwnerRefusal::EffectsMismatch)?;
            let predicate_id = open_vocabulary.property(txn, derivation, &property, at)?;
            let polarity = match assertion.polarity() {
                AssertionPolarity::Positive => Polarity::Affirmed,
                AssertionPolarity::Negative => Polarity::Denied,
            };
            let evidence = pack_evidence_ids(
                txn,
                scope,
                vec![memory],
                writer.source_group(),
                1.0,
                at,
                extractor,
            )?;
            let fact = CanonicalFact::new(
                amount.holder,
                predicate_id,
                amount.object.clone(),
                vec![first],
            )
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
            let mut statement = Statement::new_root(
                StatementId::from_bytes(amount_projection_id(id, index)),
                StatementKind::Fact,
                SubjectRef::Entity(amount.holder),
                predicate_id,
                amount.object,
                polarity,
                tier,
                writer,
                1.0,
                evidence,
                extractor,
                at,
                1,
            );
            statement.asserted_by = derivation.subject;
            statement.stated_by = stated_by;
            statement.modality =
                ClaimModality::of(assertion.modality()).ok_or(OwnerRefusal::EffectsMismatch)?;
            statement.valid_from_unix_nanos = amount_validity.from;
            statement.valid_to_unix_nanos = amount_validity.to;
            let ending = match &source_claims {
                None => txn.create_canonical_statement(
                    scope,
                    derivation.session,
                    &statement,
                    &fact,
                    keys,
                    next_claim(origin, &mut claims, at),
                )?,
                Some(claims) => {
                    let Some(restated) = claims.restated(&statement) else {
                        continue;
                    };
                    txn.restate_canonical_statement(scope, restated, &statement, &fact, keys, at)?
                }
            };
            let stored = ending.stored_id(statement.id);
            record_cell_ending(
                txn,
                scope,
                memory,
                stored,
                &ending,
                &mut rows.history,
                &mut rows.supersessions,
            )?;
            edge_ends.record(stored, &ending);
            AssertionProjection::Statement(stored).record(txn, memory, posting_time, at)?;
            rows.statements.push(stored);
            rows.counts.statements += 1;
            if let Some((subject_name, object_text)) = SpaceStatementDocument::project_text(
                &statement,
                |entity| entity_name(txn, keys, entity),
                |entity| entity_name(txn, keys, entity),
            )? {
                rows.documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id: stored,
                    subject_name,
                    predicate_id: u64::from(predicate_id.raw()),
                    predicate_name: amount.property,
                    object_text,
                    kind: StatementKind::Fact,
                    confidence: 1.0,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: derivation.session.raw(),
                });
            }
        }

        // Each holding the fact states or marks is a standing claim of its
        // holder under the system `holds` predicate, from when the fact holds.
        // A holding that violates the range `brain:holds` declares is not
        // filed; the assertion stays stored.
        for (index, holding) in effects.holdings.into_iter().enumerate() {
            if violates_holding_range(
                txn,
                scope,
                &mut holding_range,
                holding.holder,
                &holding.object,
            )? {
                record_holding_range_violation(memory, id.ordinal());
                continue;
            }
            let predicate = {
                let predicates = txn.open_table(PREDICATES_TABLE)?;
                let row = predicates
                    .get(holding.predicate.raw())?
                    .ok_or(OwnerRefusal::EffectsMismatch)?;
                row.value()
            };
            let statement_kind =
                crate::tables::predicate::decode_kind_constraint(predicate.kind_constraint)
                    .unwrap_or(StatementKind::Attribute);
            let polarity = if holding.denied {
                Polarity::Denied
            } else {
                Polarity::Affirmed
            };
            let evidence = pack_evidence_ids(
                txn,
                scope,
                vec![memory],
                writer.source_group(),
                1.0,
                at,
                extractor,
            )?;
            let fact = CanonicalFact::new(
                holding.holder,
                holding.predicate,
                holding.object.clone(),
                vec![first],
            )
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
            let mut statement = Statement::new_root(
                StatementId::from_bytes(holding_projection_id(id, index)),
                statement_kind,
                SubjectRef::Entity(holding.holder),
                holding.predicate,
                holding.object,
                polarity,
                tier,
                writer,
                1.0,
                evidence,
                extractor,
                at,
                1,
            );
            statement.asserted_by = derivation.subject;
            statement.stated_by = stated_by;
            statement.modality =
                ClaimModality::of(assertion.modality()).ok_or(OwnerRefusal::EffectsMismatch)?;
            statement.valid_from_unix_nanos = amount_validity.from;
            statement.valid_to_unix_nanos = amount_validity.to;
            let ending = match &source_claims {
                None => txn.create_canonical_statement(
                    scope,
                    derivation.session,
                    &statement,
                    &fact,
                    keys,
                    next_claim(origin, &mut claims, at),
                )?,
                Some(claims) => {
                    let Some(restated) = claims.restated(&statement) else {
                        continue;
                    };
                    txn.restate_canonical_statement(scope, restated, &statement, &fact, keys, at)?
                }
            };
            let stored = ending.stored_id(statement.id);
            record_cell_ending(
                txn,
                scope,
                memory,
                stored,
                &ending,
                &mut rows.history,
                &mut rows.supersessions,
            )?;
            edge_ends.record(stored, &ending);
            AssertionProjection::Statement(stored).record(txn, memory, posting_time, at)?;
            rows.statements.push(stored);
            rows.counts.statements += 1;
            if let Some((subject_name, object_text)) = SpaceStatementDocument::project_text(
                &statement,
                |entity| entity_name(txn, keys, entity),
                |entity| entity_name(txn, keys, entity),
            )? {
                rows.documents.push(SpaceStatementDocument {
                    space: derivation.identity.space(),
                    id: stored,
                    subject_name,
                    predicate_id: u64::from(holding.predicate.raw()),
                    predicate_name: predicate.name,
                    object_text,
                    kind: statement_kind,
                    confidence: 1.0,
                    extracted_at_unix_ms: at / 1_000_000,
                    session_id: derivation.session.raw(),
                });
            }
        }

        let mut primary = None;
        let edge_sense = match (assertion.predicate(), effects.edges.is_empty()) {
            (Some(sense), false) => {
                Some((sense, open_vocabulary.sense(txn, derivation, sense, at)?))
            }
            _ => None,
        };
        let mut sense_type = None;
        for edge in effects.edges {
            let (sense, predicate) = edge_sense.ok_or(OwnerRefusal::EffectsMismatch)?;
            let id = RelationId::from_bytes(relation_projection_id(id, edge.holder, edge.ordinal));
            let relation_type = match edge.relation {
                ProjectedRelation::Declared(relation_type) => relation_type,
                ProjectedRelation::Sense => match sense_type {
                    Some(relation_type) => relation_type,
                    None => *sense_type.insert(relation_type_intern_or_get(
                        txn,
                        DeclScope::space("brain", derivation.scope().space_id_bytes),
                        &format!("predicate_{}", predicate.raw()),
                        origin.lsn(),
                        at,
                    )?),
                },
            };
            let is_primary = matches!(edge.relation, ProjectedRelation::Declared(_))
                || edge.to_role.slot() == GenericRelationSlot::Object;
            let qualification = RelationQualification {
                polarity: assertion.polarity(),
                modality: assertion.modality(),
                recurrence: assertion.recurrence(),
            };
            let label =
                OpenRelationLabel::from_assertion(sense, predicate, edge.from_role, edge.to_role);
            let mut relation = Relation::new_root(
                id,
                relation_type,
                edge.from,
                edge.to,
                1.0,
                vec![memory],
                extractor,
                at,
                sense.is_symmetric(),
            )
            .with_assertion_qualification(qualification)
            .ok_or(OwnerRefusal::EffectsMismatch)?;
            relation.open_label = Some(label);
            (relation.valid_from_unix_nanos, relation.valid_to_unix_nanos) = validity.edge_window();
            // A derived memory's relation joins the source relation it
            // restates as one more contributor, holding over its validity.
            let restated = match &source_claims {
                None => None,
                Some(claims) => match claims.restated_relation(&relation) {
                    Some(source) => Some(source),
                    None => continue,
                },
            };
            let attribution = match derivation.subject {
                Some(subject) => RelationAttribution::Subject { subject, keys },
                None => RelationAttribution::Unattributed,
            };
            let requested = relation_request(txn, &relation)?;
            let (relation, predecessor) = match restated {
                Some(source) => {
                    if let Some(subject) = derivation.subject {
                        crate::entity::lifecycle::relation_attribute_to_subject(
                            txn, scope, source, subject,
                        )?;
                    }
                    (source, None)
                }
                None => relation_create_ordered(
                    txn,
                    scope,
                    &attribution,
                    derivation.session,
                    &relation,
                    RelationOrder::Origin {
                        claim: origin.claim(edge_ordinal),
                        at_unix_nanos: at,
                    },
                )?,
            };
            edge_ordinal = edge_ordinal.saturating_add(1);
            rows.objects
                .extend(requested.committed(relation, predecessor.as_ref()));
            if let Some(predecessor) = predecessor {
                record_relation_supersession(
                    txn,
                    scope,
                    predecessor,
                    &mut rows.history,
                    Some((memory, &mut rows.supersessions)),
                )?;
            }
            projections.record_relation(txn, id, relation)?;
            AssertionProjection::Relation(relation).record(txn, memory, posting_time, at)?;
            // Two edges of one memory that fold into one stored relation are
            // one relation of its derivation.
            if !rows.relations.contains(&relation) {
                rows.relations.push(relation);
                rows.counts.relations += 1;
            }
            if is_primary && primary.is_none() {
                primary = Some(relation);
            }
        }
        let path = match primary {
            Some(relation) => DerivedDocumentPath::Relationship { relation },
            None => DerivedDocumentPath::Occurrence { event: event_id },
        };
        // A self-report's claim is searched through the fact that tells it.
        let (Some((restatement, proof)), false) = (search_document, assertion.nested()) else {
            continue;
        };
        let proof = EvidenceSpan::new(memory, text, proof.start(), proof.end())
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        let document = DerivedSearchDocument::new(
            assertion_document_id(id),
            proof,
            path,
            fact_ids,
            restatement.to_owned(),
        )?;
        documents::publish_document(
            txn,
            derivation.identity,
            scope,
            &document,
            derivation.subject,
            keys,
        )?;
        AssertionProjection::Document(document.id()).record(txn, memory, posting_time, at)?;
        rows.search_documents.push(document);
    }
    // Every edge of a claim this memory filed or ended holds as long as the
    // cell holds the claim's value.
    edge_ends.apply(txn, scope)?;
    for mention in &effects.participants {
        write_mention(&mut rows, mention, false)?;
    }
    // A word this memory cites that begins a declared participant's name
    // stays its own entity; the pair is left for review.
    let declared: Vec<(EntityId, &str)> = effects
        .participants
        .iter()
        .map(|mention| (mention.entity, mention.text.as_ref()))
        .collect();
    let cited = short_form_spans
        .iter()
        .filter_map(|&(entity, span)| span.slice(text).ok().map(|words| (entity, words)));
    propose_short_form_merges(txn, cited, &declared, at)?;
    rows.search_documents.extend(hype::replace_hype_questions(
        txn,
        derivation.identity,
        scope,
        memory,
        text,
        derivation.subject,
        keys,
        &set.questions,
    )?);
    for alias in aliases {
        let span = alias.span();
        span.slice(text)
            .map_err(|_| SpaceDerivationInvalid::SourceSpan)?;
        let mention = MentionWrite {
            subject: derivation.subject,
            session: derivation.session,
            memory_id: memory,
            recorded_at_unix_nanos: at,
            payload: MentionPayload::named(alias.spelling()).with_resolved_from(span),
        };
        if entity_record_resolved_alias(
            txn,
            keys,
            alias.entity(),
            alias.evidence(),
            &mention,
            sighted(0),
        )? {
            rows.counts.mentions += 1;
        }
        name_arrival(alias.spelling())?;
    }
    ownership.record_mentions(txn)?;
    SpaceAssertionTable::new(
        derivation.identity,
        derivation.namespace,
        keys,
        ASSERTION_LIMITS,
    )
    .put(txn, &set.rows, derivation.subject, lsn)?;
    if let Some(ticket) = ticket {
        SchemaRebuildState::account_ticket(
            txn,
            derivation.identity,
            derivation.namespace,
            &ticket,
            SchemaTicketOutcome::Replaced,
        )
        .map_err(schema_rebuild_error)?;
    }
    if refused.iter().any(|&count| count > 0) {
        for check in ClaimRefusal::ALL {
            brain_core::derivation_timing::claims_refused(check, refused[check as usize]);
        }
        tracing::debug!(
            target: "brain_ops::write_trace",
            memory_id = %format_args!("{:032x}", u128::from(memory)),
            nested = refused[ClaimRefusal::Nested as usize],
            asked = refused[ClaimRefusal::Asked as usize],
            unbound = refused[ClaimRefusal::Unbound as usize],
            valueless = refused[ClaimRefusal::Valueless as usize],
            "write: extracted facts filed no claim"
        );
    }
    // Settled once every row of the publication is written, so an open
    // entity this memory opened and a name it binds resolves like one an
    // earlier memory opened.
    settle_arrivals(txn, scope, &arrivals.take(), at).map_err(late_error)?;
    Ok(rows)
}

/// A late-resolution failure as a derivation error: the entity fault it
/// carries, else the merge fault as stored-state corruption of the write.
fn late_error(error: EntityMergeOpError) -> SpaceDerivationError {
    match error {
        EntityMergeOpError::EntityOp(error) => error.into(),
        other => EntityOpError::Storage(crate::snapshot::version_storage_error(other)).into(),
    }
}

/// A receipt's row count, bounded by the receipt's own caps.
fn count_u32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Counts and traces one `brain:holds` claim the fact at `ordinal` of
/// `memory` states and does not file, because it violates the range the
/// schema declares for `brain:holds`. The assertion stays stored.
fn record_holding_range_violation(memory: MemoryId, ordinal: u32) {
    brain_core::derivation_timing::binding_repair(
        brain_core::derivation_timing::BindingRepair::HoldingRangeViolated,
    );
    tracing::debug!(
        target: "brain_ops::write_trace",
        memory_id = %format_args!("{:032x}", u128::from(memory)),
        ordinal,
        constraint = "holding_range",
        "write: holding violates the declared range of brain:holds; not filed"
    );
}

/// Whether `holder` holding `object` under `brain:holds` violates the range
/// the schema in force in `scope` declares: an entity recorded as an agent
/// kind held by one recorded as a non-agent kind ("Writing holds Jivara").
/// A held value that is no entity, or a side with no recorded kind, never
/// violates it, and every other holding keeps its declared part semantics
/// ("the tart holds raspberries"). `range` is read once, when first needed.
fn violates_holding_range(
    txn: &WriteTransaction,
    scope: RowScope,
    range: &mut Option<crate::attribution::HoldingRange>,
    holder: EntityId,
    object: &StatementObject,
) -> Result<bool, SpaceDerivationError> {
    let StatementObject::Entity(held) = *object else {
        return Ok(false);
    };
    let kind = |entity| -> Result<Option<String>, SpaceDerivationError> {
        Ok(entity_identity_get_inside_wtxn(txn, entity)?.and_then(|row| row.kind))
    };
    let (Some(holder), Some(held)) = (kind(holder)?, kind(held)?) else {
        return Ok(false);
    };
    let range = match range {
        Some(range) => range,
        unread => unread.insert(crate::attribution::HoldingRange::of_space_inside_wtxn(
            txn, scope,
        )?),
    };
    Ok(!range.admits(Some(&holder), Some(&held)))
}

/// When one projected fact holds and happened. Its statement and every edge
/// it projects carry this one validity, so a relation reads the same time as
/// the statement of the assertion that projected it; only an intended or
/// scheduled event's edges add the time it comes to pass.
///
/// - A standing claim — a state, or a stated property value whatever its
///   kind — holds from one start ([`standing_valid_from`]). A state's
///   window ends only where its time states an end ("until Friday",
///   "2024-01-01/2024-12-31"), never because the time names a day ("as of
///   today"); a property value holds until a later value of the property
///   replaces it.
/// - An event happened at its resolved start and is no standing claim, so it
///   has no validity ("Mia moved to Quito last month" → event_at only).
/// - An intended or scheduled event comes to pass at its resolved start: its
///   statement stays an event, and the edges it projects hold from that start
///   ("the standup moves to room 4 on Monday" → edges valid from Monday). One
///   with no resolved start projects edges with no validity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FactValidity {
    from: Option<u64>,
    to: Option<u64>,
    event_at: Option<u64>,
    /// The resolved start of an intended or scheduled event.
    comes_to_pass_at: Option<u64>,
}

impl FactValidity {
    /// An event happened at its resolved start and holds no window; an
    /// intended or scheduled one comes to pass at that start.
    fn event(
        modality: brain_core::nodes::Modality,
        (start, end): (Option<u64>, Option<u64>),
    ) -> Self {
        let event_at = end.and(start);
        let planned = matches!(
            modality,
            brain_core::nodes::Modality::Intended | brain_core::nodes::Modality::Scheduled
        );
        Self {
            from: None,
            to: None,
            event_at,
            comes_to_pass_at: event_at.filter(|_| planned),
        }
    }

    /// The window the fact's edges hold over: the claim's own window, else
    /// from the time an intended or scheduled event comes to pass.
    fn edge_window(self) -> (Option<u64>, Option<u64>) {
        (self.from.or(self.comes_to_pass_at), self.to)
    }

    /// A standing claim holds from [`standing_valid_from`] and ends where its
    /// cited time states an end ("until Friday"). A period that only bounds
    /// when a property value held ("during the June window") states no end
    /// of that value, nor does a period that ends in the unit its source was
    /// said in ("since Tuesday" through the day of writing).
    fn standing(
        assertion: &brain_core::nodes::Assertion,
        property: bool,
        (start, end): (Option<u64>, Option<u64>),
        reference: Option<u64>,
    ) -> Self {
        let time = assertion.time();
        let states_end = time.is_some_and(|time| time.states_end());
        let bounding = time.is_some_and(|time| {
            time.precision() == brain_core::time::TimePrecision::UnknownWithinRange
        });
        let start_unit_end = time.and_then(|time| match time.start_unit_end() {
            AssertionTimeBound::Known(point) | AssertionTimeBound::Uncertain(point) => {
                instant_nanos(point)
            }
            _ => None,
        });
        // A period whose last unit holds the reference instant ends where the
        // source was said: "chest pain since Tuesday", resolved through the
        // day of writing, says the state held then, never that it ended.
        let end_unit_start = time.and_then(|time| match time.end_unit_start() {
            AssertionTimeBound::Known(point) | AssertionTimeBound::Uncertain(point) => {
                instant_nanos(point)
            }
            _ => None,
        });
        let ends_when_said = matches!(
            (end_unit_start, reference, end),
            (Some(unit), Some(said), Some(end)) if unit <= said && said < end
        );
        // A time the fact only inherits from its memory, citing no words,
        // does not date the claim; the reference instant does.
        let cited = time
            .is_some_and(|time| time.span().is_some())
            .then_some(CitedPeriod {
                start,
                start_unit_end,
            });
        Self {
            from: standing_valid_from(cited, reference),
            to: end.filter(|_| states_end && (!property || !bounding) && !ends_when_said),
            event_at: None,
            comes_to_pass_at: None,
        }
    }

    /// The validity of one projected fact. A fact whose cited time is the
    /// value its statement states ("the filing deadline is March 3") is never
    /// dated by that time: it holds from the earliest dated start the
    /// memory's other facts give the same subject ("starting Monday the
    /// standup moves to 10:00"), else from the reference instant.
    fn of(
        assertion: &brain_core::nodes::Assertion,
        dated_by: &brain_core::nodes::Assertion,
        statement: Option<&assertion_projection::StatementEffect>,
        resolved_time: Option<AssertionTimeBounds>,
        reference: Option<u64>,
        dated_starts: &DatedStarts,
    ) -> Self {
        let property = states_open_property(assertion);
        if !property && assertion.kind() == AssertionKind::Event {
            return Self::event(assertion.modality(), validity_bounds(resolved_time));
        }
        if statement.is_some_and(|statement| value_is_cited_time(assertion, &statement.object)) {
            return Self {
                from: dated_starts.of_subject(assertion).or(reference),
                to: None,
                event_at: None,
                comes_to_pass_at: None,
            };
        }
        Self::standing(
            dated_by,
            property,
            validity_bounds(resolved_time),
            reference,
        )
    }
}

/// Whether a fact states a value of a property under an open predicate.
fn states_open_property(assertion: &brain_core::nodes::Assertion) -> bool {
    assertion.property().is_some()
        && assertion
            .predicate()
            .is_some_and(|sense| sense.resolution() == PredicateResolution::Open)
}

/// One stated value of one property of one subject, affirmed or denied.
#[derive(Clone, Debug, PartialEq)]
pub struct StatedPiece {
    pub subject: EntityId,
    pub property: String,
    pub object: StatementObject,
    pub affirmed: bool,
}

impl StatedPiece {
    fn of(assertion: &brain_core::nodes::Assertion, object: &StatementObject) -> Option<Self> {
        Some(Self {
            subject: crate::space_assertion::subject_entity(assertion)?,
            property: assertion.property()?.name().to_lowercase(),
            object: object.clone(),
            affirmed: assertion.polarity() == AssertionPolarity::Positive,
        })
    }
}

/// The stated ends of a memory's property values. The compose contract splits
/// a fact that spans its said-at into the part already holding (actual, from
/// the said-at) and the part to come (scheduled, from the next day to where
/// the source says it ends): "until Friday the pool closes at 18:00", said on
/// Thursday, is 18:00 today and 18:00 Friday to Friday. The pieces are one
/// value, so a piece holding with no end ends where a piece of the same value
/// that continues it does: one starting no later than a day after it and
/// ending after its start.
#[derive(Debug, Default)]
pub struct StatedEnds(Vec<(StatedPiece, u64, u64)>);

impl StatedEnds {
    const CONTINUATION_GAP_NANOS: u64 = 86_400_000_000_000;

    fn of(
        assertions: &[ReplayAssertionEffects<'_>],
        times: &BTreeMap<u32, Option<AssertionTimeBounds>>,
        dated_starts: &DatedStarts,
    ) -> Self {
        let mut ends = Self::default();
        for projected in assertions {
            let assertion = projected.row.assertion();
            let Some(statement) = projected.effects.statement.as_ref() else {
                continue;
            };
            if assertion.nested() {
                continue;
            }
            let Some(piece) = StatedPiece::of(assertion, &statement.object) else {
                continue;
            };
            let validity = FactValidity::of(
                assertion,
                assertion,
                Some(statement),
                times.get(&projected.row.id().ordinal()).copied().flatten(),
                projected.effects.reference_unix_nanos,
                dated_starts,
            );
            if let (Some(from), Some(to)) = (validity.from, validity.to) {
                ends.record(piece, from, to);
            }
        }
        ends
    }

    pub fn record(&mut self, piece: StatedPiece, from: u64, to: u64) {
        self.0.push((piece, from, to));
    }

    /// The end of the latest-ending piece that continues `piece` held from
    /// `from`.
    pub fn continuation(&self, piece: &StatedPiece, from: u64) -> Option<u64> {
        let reach = from.saturating_add(Self::CONTINUATION_GAP_NANOS);
        self.0
            .iter()
            .filter(|(other, start, end)| other == piece && *start <= reach && *end > from)
            .map(|(_, _, end)| *end)
            .max()
    }
}

/// The earliest dated start each subject's facts in one memory cite, read
/// from every fact whose cited time says when it holds rather than what its
/// value is.
struct DatedStarts(HashMap<EntityId, u64>);

impl DatedStarts {
    fn of(
        assertions: &[ReplayAssertionEffects<'_>],
        times: &BTreeMap<u32, Option<AssertionTimeBounds>>,
    ) -> Self {
        let mut starts: HashMap<EntityId, u64> = HashMap::new();
        for projected in assertions {
            let assertion = projected.row.assertion();
            if assertion.nested() || assertion.time().is_none_or(|time| time.span().is_none()) {
                continue;
            }
            // A property value whose value is its own cited time says what the
            // value is, not when anything holds; any other fact's cited time
            // dates it ("moves ... starting the 21st").
            if assertion.property().is_some()
                && projected
                    .effects
                    .statement
                    .as_ref()
                    .is_some_and(|statement| value_is_cited_time(assertion, &statement.object))
            {
                continue;
            }
            let (Some(subject), Some(Some(bounds))) = (
                crate::space_assertion::subject_entity(assertion),
                times.get(&projected.row.id().ordinal()),
            ) else {
                continue;
            };
            if let (Some(start), _) = validity_bounds(Some(*bounds)) {
                starts
                    .entry(subject)
                    .and_modify(|earliest| *earliest = (*earliest).min(start))
                    .or_insert(start);
            }
        }
        Self(starts)
    }

    fn of_subject(&self, assertion: &brain_core::nodes::Assertion) -> Option<u64> {
        crate::space_assertion::subject_entity(assertion)
            .and_then(|subject| self.0.get(&subject).copied())
    }
}

/// The resolved period a standing claim's time cites in its memory's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CitedPeriod {
    pub start: Option<u64>,
    /// The end of the calendar unit the stated start names ("since Monday" →
    /// the end of that Monday).
    pub start_unit_end: Option<u64>,
}

/// When a standing claim — a present-tense state or a stated property value
/// — starts to hold, one rule for both:
/// - no cited time ("Priya manages Warehouse B", "Neria is the procurement
///   lead"): the reference instant (the covering said-at, else the memory's
///   recorded ingestion time), since the claim is stated as holding now;
/// - a cited period whose start names the calendar unit holding the
///   reference instant ("as of today", "this month", "from today until
///   Friday"): the reference instant, the finer of the two;
/// - any other cited period ("since Monday" said on Thursday, "since March",
///   "starting next Monday"): its start, the year of a yearless date as the
///   time inferred it ("as of March 1" → the coming March 1).
///
/// A later write of the same claim therefore supersedes an earlier one even
/// when neither states a time, whatever verb or kind stated it.
/// Whether a fact's start is one its own words state: a time it cites that
/// resolves to a start. Words with no date ("no longer", "before the move")
/// state no start, so the fact is dated by its reference instant exactly as
/// when it cites no time at all.
fn cites_start(
    dated_by: &brain_core::nodes::Assertion,
    dated_time: Option<AssertionTimeBounds>,
) -> bool {
    dated_by.time().is_some_and(|time| time.span().is_some())
        && validity_bounds(dated_time).0.is_some()
}

pub fn standing_valid_from(cited: Option<CitedPeriod>, reference: Option<u64>) -> Option<u64> {
    let Some(CitedPeriod {
        start,
        start_unit_end,
    }) = cited
    else {
        return reference;
    };
    match (start, reference) {
        (Some(start), Some(reference))
            if start <= reference
                && start_unit_end.is_some_and(|unit_end| reference < unit_end) =>
        {
            Some(reference)
        }
        (Some(start), _) => Some(start),
        (None, reference) => reference,
    }
}

/// Records what a projected claim did to its `(subject, predicate)` cell in
/// the history of every memory it changed:
/// - each claim it superseded logs `FactSuperseded` in the memories that
///   evidence that claim, naming `memory` as the memory that superseded it;
/// - a claim superseded on arrival logs `FactSuperseded` in `memory`, naming
///   a memory evidencing the claim that holds the cell.
///
/// Admitted, folded and contested claims change no other memory's facts; a
/// contest stays on record as the cell's open dispute.
fn record_cell_ending(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    stored: StatementId,
    ending: &crate::statement::CellEnding,
    history: &mut DerivationHistory,
    supersessions: &mut memory_links::Supersessions,
) -> Result<(), SpaceDerivationError> {
    use crate::statement::CellEnding;
    let evidence = |id: StatementId| -> Result<Vec<MemoryId>, SpaceDerivationError> {
        let rows = txn.open_statement_rows()?;
        let Some(row) = rows.get(&id.to_bytes())? else {
            return Ok(Vec::new());
        };
        let row = row.value();
        if row.scope() != scope {
            return Ok(Vec::new());
        }
        let statement = crate::tables::statement::statement_from_metadata(&row)
            .ok_or(StatementOpError::DecodeFailed)?;
        let mut memories = crate::statement::read_evidence_ids_w(txn, scope, &statement.evidence)?;
        let mut seen = HashSet::new();
        memories.retain(|evidenced| seen.insert(*evidenced));
        Ok(memories)
    };
    match ending {
        CellEnding::Won { superseded, .. } => {
            for &old in superseded {
                for evidenced in evidence(old)? {
                    if evidenced != memory {
                        history.record(
                            evidenced,
                            HistoryChange::FactSuperseded(old.to_bytes()),
                            Some(memory),
                        );
                        supersessions.record(memory, evidenced);
                    }
                }
            }
        }
        CellEnding::Lost { winner } => {
            let winners: Vec<MemoryId> = evidence(*winner)?
                .into_iter()
                .filter(|evidenced| *evidenced != memory)
                .collect();
            for &newer in &winners {
                supersessions.record(newer, memory);
            }
            history.record(
                memory,
                HistoryChange::FactSuperseded(stored.to_bytes()),
                winners.first().copied(),
            );
        }
        CellEnding::Scheduled { succeeds } => {
            for &earlier in succeeds {
                for evidenced in evidence(earlier)? {
                    supersessions.record(memory, evidenced);
                }
            }
        }
        CellEnding::Admitted | CellEnding::Folded { .. } | CellEnding::Contested { .. } => {}
    }
    Ok(())
}

/// The predicate identities used when publishing an assertion.
struct OpenVocabulary;

impl OpenVocabulary {
    /// The space's predicate for this open sense, coined on first use, with
    /// the words the source wrote for it recorded as one of its surfaces.
    fn predicate(
        &self,
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        sense: &brain_core::nodes::AssertionPredicate,
        at: u64,
    ) -> Result<PredicateId, SpaceDerivationError> {
        let space = derivation.scope().space_id_bytes;
        let id = crate::schema::predicate::predicate_intern_open(
            txn,
            space,
            sense.base_form(),
            sense.definition(),
            derivation.stamp().origin().lsn(),
            at,
        )?;
        if let Some(words) = sense.text() {
            crate::schema::predicate::predicate_record_surface(
                txn,
                space,
                id,
                sense.base_form(),
                words,
            )?;
        }
        Ok(id)
    }

    /// The space's predicate for a stated property, coined on first use with
    /// the cardinality that first use declares.
    fn property(
        &self,
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        property: &brain_core::nodes::StateProperty,
        at: u64,
    ) -> Result<PredicateId, SpaceDerivationError> {
        Ok(crate::schema::predicate::predicate_intern_property(
            txn,
            derivation.scope().space_id_bytes,
            property,
            derivation.stamp().origin().lsn(),
            at,
        )?)
    }

    /// The canonical predicate an assertion states: its declared predicate,
    /// else the space's predicate for the property it states a value of, else
    /// the space's open predicate for its sense; none without a predicate.
    fn canonical(
        &self,
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        assertion: &brain_core::nodes::Assertion,
        at: u64,
    ) -> Result<Option<PredicateId>, SpaceDerivationError> {
        let Some(sense) = assertion.predicate() else {
            return Ok(None);
        };
        Ok(Some(match sense.resolution() {
            PredicateResolution::Declared(id) => id,
            PredicateResolution::Open => match assertion.property() {
                Some(property) => {
                    let id = self.property(txn, derivation, property, at)?;
                    if let Some(words) = sense.text() {
                        let space = derivation.scope().space_id_bytes;
                        let base = sense.base_form();
                        for spelling in [base, words] {
                            crate::schema::predicate::predicate_record_surface(
                                txn,
                                space,
                                id,
                                property.name(),
                                spelling,
                            )?;
                        }
                        crate::schema::predicate::predicate_record_property_prefixes(
                            txn, space, id, base,
                        )?;
                    }
                    id
                }
                None => self.predicate(txn, derivation, sense, at)?,
            },
        }))
    }

    /// The predicate sense used by a graph edge, independent of the cell
    /// holding a property's value.
    fn sense(
        &self,
        txn: &WriteTransaction,
        derivation: &SpaceDerivation,
        sense: &brain_core::nodes::AssertionPredicate,
        at: u64,
    ) -> Result<PredicateId, SpaceDerivationError> {
        match sense.resolution() {
            PredicateResolution::Declared(id) => Ok(id),
            PredicateResolution::Open => self.predicate(txn, derivation, sense, at),
        }
    }
}

/// Identify an assertion edge by its bound role positions. The declared pair
/// has its own identity.
fn relation_projection_id(id: AssertionId, holder: Option<u32>, link: Option<u32>) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-relation");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    if let Some(link) = link {
        hash.update(&link.to_le_bytes());
    }
    if let Some(holder) = holder {
        hash.update(b"holder");
        hash.update(&holder.to_le_bytes());
    }
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

fn assertion_document_id(id: AssertionId) -> StatementId {
    StatementId::from_bytes(projection_id(id, "brain:assertion-document"))
}

/// The id of the claim one stated amount of an assertion files: one per
/// amount, in the order the assertion states them.
fn amount_projection_id(id: AssertionId, index: usize) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-amount");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    hash.update(&(index as u64).to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

/// The id of the `index`-th holding an assertion files.
fn holding_projection_id(id: AssertionId, index: usize) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-holding");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    hash.update(&(index as u64).to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

/// Records each entity's class in the space's class indexes, interning the
/// class noun as the space's open class type, registered to the earliest
/// write at or before `origin` that named it. A noun that cannot name a type
/// and a derivation at the namespace base record nothing.
pub fn tag_entity_classes<'a>(
    txn: &WriteTransaction,
    scope: RowScope,
    classes: impl Iterator<Item = &'a ClassEffect>,
    origin: brain_core::derivation_order::OriginKey,
    at: u64,
) -> Result<(), SpaceDerivationError> {
    use crate::tables::entity_class::ClassTagWriter;
    use crate::tables::entity_type::{
        intern_open_class_type_ordered, OpenClassName, OpenClassTypeError,
    };

    let mut classes = classes.peekable();
    if classes.peek().is_none() {
        return Ok(());
    }
    let mut tags = ClassTagWriter::open(txn)?;
    for effect in classes {
        let Ok(name) = OpenClassName::parse(&effect.class) else {
            continue;
        };
        let class = match intern_open_class_type_ordered(txn, scope, &name, Some(origin), at) {
            Ok(class) => class,
            Err(OpenClassTypeError::BaseScope) => return Ok(()),
            Err(OpenClassTypeError::Registry(error)) => {
                return Err(EntityOpError::Table(table_error(error)).into())
            }
        };
        let Some(entity) = class_holder(txn, scope, effect.entity)? else {
            continue;
        };
        tags.tag(scope, entity, class)?;
    }
    Ok(())
}

/// The entity a class of `id` is recorded on: the live end of its merge
/// redirect chain in `scope`, since a merged entity holds no class. None
/// when the chain ends outside `scope`, at a tombstone, or exceeds
/// [`crate::entity::ops::MERGE_REDIRECT_MAX_HOPS`].
fn class_holder(
    txn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<Option<EntityId>, SpaceDerivationError> {
    let mut current = id;
    for _ in 0..=crate::entity::ops::MERGE_REDIRECT_MAX_HOPS {
        let Some(row) = entity_identity_get_inside_wtxn(txn, current)? else {
            return Ok(None);
        };
        if row.scope() != scope || row.is_tombstoned() {
            return Ok(None);
        }
        match row.merged_into() {
            Some(next) => current = next,
            None => return Ok(Some(current)),
        }
    }
    Ok(None)
}

/// The id of the statement the `index`-th co-subject of an assertion files
/// beside the assertion's own statement (index 0).
fn shared_projection_id(id: AssertionId, index: usize) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:assertion-shared-statement");
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    hash.update(&(index as u64).to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

pub fn projection_id(id: AssertionId, domain: &'static str) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key(domain);
    hash.update(&id.memory_id().to_be_bytes());
    hash.update(&id.generation().get().to_le_bytes());
    hash.update(&id.ordinal().to_le_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

fn instant_nanos(point: brain_core::time::TimePoint) -> Option<u64> {
    timeline_nanos(point).and_then(|nanos| u64::try_from(nanos).ok())
}

/// A resolved time point on the timeline: an instant as resolved, and a
/// calendar time whose zone fixes no offset read as UTC, the rule a memory's
/// said-at follows. `None` outside the signed 64-bit nanosecond range.
fn timeline_nanos(point: brain_core::time::TimePoint) -> Option<i64> {
    match point {
        brain_core::time::TimePoint::Instant(nanos) => i64::try_from(nanos).ok(),
        brain_core::time::TimePoint::Civil(civil) => i64::try_from(civil.utc_nanos()).ok(),
    }
}

/// When what a fact states happened or began: the time its own words cite,
/// or for a told fact citing none the time its telling cites, as resolved.
/// None for a fact citing no time, which its memory's said-at dates, and for
/// a time whose start does not resolve. Approximate when the source says so
/// ("around"), when either resolved bound is uncertain, or when the time only
/// bounds a range it fell in.
///
/// - "started warfarin on 2024-03-02" → `[2024-03-02, 2024-03-03)`.
/// - "deployed v2 around 10:00" → from 10:00, approximate.
fn occurred_time(
    dated_by: &brain_core::nodes::Assertion,
    dated_time: Option<AssertionTimeBounds>,
) -> Option<brain_core::OccurredTime> {
    let time = dated_by.time().filter(|time| time.span().is_some())?;
    let bounds = dated_time?;
    let point = |bound| match bound {
        AssertionTimeBound::Known(point) => Some((timeline_nanos(point)?, false)),
        AssertionTimeBound::Uncertain(point) => Some((timeline_nanos(point)?, true)),
        _ => None,
    };
    let (start, start_uncertain) = point(bounds.start())?;
    let end = point(bounds.end());
    let ranged = time.precision() == brain_core::time::TimePrecision::UnknownWithinRange;
    brain_core::OccurredTime::new(
        start,
        end.map(|(end, _)| end),
        time.approximate()
            || ranged
            || start_uncertain
            || end.is_some_and(|(_, uncertain)| uncertain),
    )
}

/// The bounds a claim's validity or an event's time reads: a known point, or
/// a point whose year the time inferred ("As of March 1" → the coming March
/// 1; "Neria signed it on March 3" → the past March 3).
fn validity_bounds(bounds: Option<AssertionTimeBounds>) -> (Option<u64>, Option<u64>) {
    let instant = |bound| match bound {
        AssertionTimeBound::Known(point) | AssertionTimeBound::Uncertain(point) => {
            instant_nanos(point)
        }
        _ => None,
    };
    bounds.map_or((None, None), |bounds| {
        (instant(bounds.start()), instant(bounds.end()))
    })
}

/// The cell order of the next fact a derivation publishes: its write's
/// origin, then the fact's position among the derivation's facts.
fn next_claim(
    origin: brain_core::derivation_order::OriginKey,
    claims: &mut u32,
    at_unix_nanos: u64,
) -> crate::statement::CanonicalOrder {
    let claim = origin.claim(*claims);
    *claims = claims.saturating_add(1);
    crate::statement::CanonicalOrder::Origin {
        claim,
        at_unix_nanos,
    }
}
