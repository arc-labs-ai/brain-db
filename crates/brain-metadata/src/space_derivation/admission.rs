//! Admission of one memory's composed facts against the owner's pinned vocabulary and
//! the space's live entities: every spelling resolves to one entity, is staged as a new
//! one, or is refused.

use std::cell::{Cell, RefCell};

use brain_core::conflict_key::{ConflictKey, ResolutionTrace};
use brain_core::derivation_timing::{IdentityPath, IdentityPaths};
use std::collections::{BTreeMap, HashMap};

use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use brain_core::nodes::assertion_derivation::{
    nested_ordinals, AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition,
    AdmitReceiptRow, AssertionCandidate, AssertionSetRows, CandidateOutcome, CandidateRef,
    CandidateSourceRole, ComposeReason, ComposeRefusal, DerivationError, DetectionLabelId,
    FactField, FactFieldPath, FactLinkKind, FactPathSegment, LabelGroupKind,
};
use brain_core::nodes::{AssertionEntityType, AssertionTimeBound, AssertionTimeBounds, EntityKind};
use brain_core::{EntityId, EntityTypeId, PredicateId};

use crate::assertion_ports::{prepare_set, AdmissionInput, OwnerRefusal, PreparedAssertionSet};
use crate::entity::ops::{
    entity_identity_get_inside_wtxn, kind_qualified_tag, name_tag_of, normalize_name,
    resolve_assertion_entity, resolve_assertion_spelling, AssertionEntityEvidence,
    AssertionEntityResolution, NamedBy, OPEN_ASSERTION_ENTITY_TYPE,
};
use crate::entity::partial_names::{entity_named_in_part, PartialName};
use crate::schema::declared::{ActiveVocabulary, PredicateMatch};
use crate::sets::HoldsPredicate;
use crate::tables::entity_mention::{EntityKeys, NameTag, SubjectId};
use crate::StatementWriteTransaction;

use super::admission_bind::{
    names_known_entity, AdmissionBindings, AdmissionResolver, EntityEvidence, Naming,
    ResolvedEntity,
};
use super::admission_graph::ValidatedCandidateGraph;
use super::assertion_projection::{
    project_assertions, EntityCreation, ParticipantMention, StagedEntities,
};
use super::conflict_keys::{
    fold_key, kind_key, name_key, spelling_keys, word_keys, MAX_RESULT_KEYS,
};
use super::name_fold::{entity_folded_alike, FoldedName};
use super::{
    active_memory, admission_graph, assertion_projection, check_active_schema, citation_text_error,
    holder_of_tag, live_entity_in, open_source_text, receipts, restatement,
    schema_ticket_for_attempt, source_str, tag_holder, SpaceDerivation, SpaceDerivationError,
    TagHolder, ASSERTION_LIMITS,
};

/// A known name's entity and its declared type, when it has one.
type KnownEntity = (EntityId, Option<EntityTypeId>);

/// What a spelling names among the space's live entities and the ones this
/// admission staged, across every entity type.
#[derive(Clone, Copy)]
enum KnownName {
    Absent,
    One(KnownEntity),
    Several,
}

/// Entities an admission staged per name, each with the kind it was staged
/// under.
type StagedNames = BTreeMap<(EntityTypeId, NameTag), Vec<(Option<EntityKind>, EntityId)>>;

/// Entities an admission staged under a description's name, per type, kind
/// and folded name.
type StagedFolds = HashMap<(EntityTypeId, EntityKind, FoldedName), EntityId>;

struct OwnerAdmission<'a> {
    txn: &'a StatementWriteTransaction,
    keys: &'a dyn EntityKeys,
    input: &'a AdmissionInput<'a>,
    vocabulary: &'a ActiveVocabulary,
    source_types: &'a dyn Fn(CandidateSourceRole) -> Option<EntityTypeId>,
    subject: Option<SubjectId>,
    finding_types: BTreeMap<(u32, u32), Option<EntityTypeId>>,
    creations: RefCell<BTreeMap<EntityId, EntityCreation>>,
    /// The kind each existing entity the space holds without one takes from
    /// this memory's evidence: the first kind resolution gave it.
    settled: RefCell<BTreeMap<EntityId, EntityKind>>,
    /// Entities staged per name, each with the kind it was staged under.
    names: RefCell<StagedNames>,
    /// Entities staged under a description's name, by its fold.
    folds: RefCell<StagedFolds>,
    /// Known-name lookups by normalised spelling; cleared when a name is staged.
    known: RefCell<HashMap<String, KnownName>>,
    /// For a derived memory, the entities its sources bound: it refers to
    /// these alone and creates none.
    restating: Option<restatement::RestatedEntities>,
    /// The identity paths this admission's resolutions took other than the
    /// exact name, with the index entries each read.
    trace: RefCell<ResolutionTrace>,
    error: Cell<Option<SpaceDerivationError>>,
}

impl AdmissionResolver for OwnerAdmission<'_> {
    fn resolve_predicate(&self, surface: &str) -> Option<PredicateId> {
        match self.vocabulary.resolve_predicate(surface) {
            PredicateMatch::Declared { definition, .. } => Some(definition.id),
            PredicateMatch::Unresolved => None,
        }
    }

    fn resolve_entity(
        &self,
        input: &AdmissionInput<'_>,
        evidence: EntityEvidence<'_>,
        proposed_type: Option<&AssertionEntityType>,
        naming: Naming,
    ) -> Option<ResolvedEntity> {
        let proposed_declaration = || {
            self.vocabulary
                .resolve_entity_type(proposed_type?.base_form())
        };
        let labels = input.schema().detection_labels();
        let kind_of = |label: DetectionLabelId| {
            (labels.kind(label) == Some(LabelGroupKind::Entity))
                .then(|| labels.get(label))
                .flatten()
                .and_then(|label| EntityKind::of_label(&label.key))
        };
        let kind = match &evidence {
            EntityEvidence::Finding(finding) => kind_of(finding.label),
            EntityEvidence::Named { label, .. } => label.and_then(kind_of),
            // The creator takes the kind its source declares; a source agent
            // otherwise takes the kind every referent finding spelling its
            // name agrees on.
            EntityEvidence::Source { role, identity } => {
                let declared = (*role == CandidateSourceRole::Creator)
                    .then(|| input.source_context()?.utterance().creator_kind())
                    .flatten()
                    .and_then(|kind| EntityKind::new(kind.as_str()));
                declared.or_else(|| {
                    let mut kinds = input.findings().as_slice().iter().filter_map(|finding| {
                        (finding.span.slice(input.text()).ok()? == *identity)
                            .then(|| kind_of(finding.label))
                            .flatten()
                    });
                    kinds
                        .next()
                        .filter(|first| kinds.all(|other| other == *first))
                })
            }
        };
        let (id, entity_type) = match evidence {
            EntityEvidence::Named { span, label, name } => {
                let entity_type = label
                    .and_then(|label| labels.get(label))
                    .and_then(|label| label.entity_type)
                    .or_else(|| {
                        self.finding_types
                            .get(&(span.start(), span.end()))
                            .copied()
                            .flatten()
                    })
                    .or_else(|| match proposed_type?.resolution() {
                        brain_core::nodes::EntityTypeResolution::Declared(id)
                            if self.vocabulary.declares_entity_type(id) =>
                        {
                            Some(id)
                        }
                        _ => None,
                    })
                    .or_else(proposed_declaration)
                    .unwrap_or(OPEN_ASSERTION_ENTITY_TYPE);
                let id = match name {
                    // A role's referent resolves by the composer's name.
                    Some(name) => {
                        self.resolve_spelling(entity_type, name, kind.clone(), false, naming)
                    }
                    None => self.resolve_identity(
                        entity_type,
                        AssertionEntityEvidence::Text(span),
                        kind.clone(),
                        false,
                        naming,
                    ),
                };
                (id, entity_type)
            }
            EntityEvidence::Finding(finding) => {
                let label = input.schema().detection_labels().get(finding.label)?;
                if let Some(declared) = label.entity_type {
                    (
                        self.resolve_identity(
                            declared,
                            AssertionEntityEvidence::Finding(finding.id),
                            kind.clone(),
                            false,
                            naming,
                        ),
                        declared,
                    )
                } else {
                    let entity_type = self
                        .finding_types
                        .get(&(finding.span.start(), finding.span.end()))
                        .copied()
                        .flatten()
                        .or_else(proposed_declaration)
                        .unwrap_or(OPEN_ASSERTION_ENTITY_TYPE);
                    (
                        self.resolve_identity(
                            entity_type,
                            AssertionEntityEvidence::Finding(finding.id),
                            kind.clone(),
                            false,
                            naming,
                        ),
                        entity_type,
                    )
                }
            }
            EntityEvidence::Source { role, identity } => {
                let entity_type = (self.source_types)(role)
                    .or_else(|| {
                        let labels = input.schema().detection_labels();
                        let mut types = input.findings().as_slice().iter().filter_map(|finding| {
                            (finding.span.slice(input.text()).ok()? == identity)
                                .then(|| labels.get(finding.label)?.entity_type)
                                .flatten()
                        });
                        let entity_type = types.next()?;
                        types
                            .all(|other| other == entity_type)
                            .then_some(entity_type)
                    })
                    .or_else(|| match proposed_type?.resolution() {
                        brain_core::nodes::EntityTypeResolution::Declared(id)
                            if self.vocabulary.declares_entity_type(id) =>
                        {
                            Some(id)
                        }
                        _ => None,
                    })
                    .or_else(proposed_declaration)
                    .or_else(|| proposed_type.map(|_| OPEN_ASSERTION_ENTITY_TYPE))?;
                (
                    self.resolve_spelling(entity_type, identity, kind, true, naming),
                    entity_type,
                )
            }
        };
        Some(ResolvedEntity {
            id: id?,
            declared_type: (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type),
        })
    }

    /// The entity `spelling` names. A derived memory names only an entity
    /// its sources bound: by a name or alias of the space, else by the words
    /// of one bound entity's name in order ("T-12" → "Sensor T-12").
    fn known_entity(&self, spelling: &str) -> Option<ResolvedEntity> {
        let Some(bound) = &self.restating else {
            return self.known_spelling(spelling);
        };
        if let Some(known) = self
            .known_spelling(spelling)
            .filter(|known| bound.contains(known.id))
        {
            return Some(known);
        }
        self.subject?;
        match bound.by_words(self.txn, self.keys, spelling) {
            Ok(found) => found.map(|(id, entity_type)| ResolvedEntity {
                id,
                declared_type: (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type),
            }),
            Err(error) => {
                self.error.set(Some(error));
                None
            }
        }
    }
}

impl OwnerAdmission<'_> {
    /// The live entity of the space, or one this admission already
    /// resolved, whose name or alias is `spelling`.
    fn known_spelling(&self, spelling: &str) -> Option<ResolvedEntity> {
        match self.known_name(spelling)? {
            KnownName::One((id, declared_type)) => Some(ResolvedEntity { id, declared_type }),
            KnownName::Absent | KnownName::Several => None,
        }
    }

    /// What `spelling` names as a name or alias among the space's live
    /// entities and the ones this admission staged. `None` for a memory
    /// without a subject, a blank or over-long spelling, or a store fault,
    /// which is kept for the admission to return.
    fn known_name(&self, spelling: &str) -> Option<KnownName> {
        self.subject?;
        let key = normalize_name(spelling);
        if key.is_empty() || spelling.len() > MAX_SLOT_SPAN_BYTES {
            return None;
        }
        if let Some(known) = self.known.borrow().get(&key) {
            return Some(*known);
        }
        let scope = self.input.scope();
        let mut found = None;
        let mut ambiguous = false;
        let mut read = Vec::new();
        for entity_type in std::iter::once(OPEN_ASSERTION_ENTITY_TYPE)
            .chain(self.vocabulary.declared_entity_types())
        {
            let staged: Vec<EntityId> = match name_tag_of(self.keys, entity_type, spelling) {
                Ok(tag) => {
                    read.extend(spelling_keys(entity_type, tag));
                    self.names
                        .borrow()
                        .get(&(entity_type, tag))
                        .map(|staged| staged.iter().map(|&(_, id)| id).collect())
                        .unwrap_or_default()
                }
                Err(error) => {
                    self.error.set(Some(error.into()));
                    return None;
                }
            };
            let committed = match resolve_assertion_spelling(
                self.txn,
                self.keys,
                scope,
                entity_type,
                spelling,
                None,
            ) {
                Ok(AssertionEntityResolution::Existing(id, by)) => {
                    self.note_named_by(entity_type, by);
                    Some(id)
                }
                Ok(
                    AssertionEntityResolution::Several(_)
                    | AssertionEntityResolution::Unresolved(_),
                ) => {
                    ambiguous = true;
                    None
                }
                Ok(AssertionEntityResolution::Vacant { .. }) => None,
                Err(error) => {
                    self.error.set(Some(error.into()));
                    return None;
                }
            };
            for id in staged.into_iter().chain(committed) {
                ambiguous |= found.is_some_and(|(other, _)| other != id);
                found = Some((
                    id,
                    (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type),
                ));
            }
        }
        let known = match found {
            _ if ambiguous => {
                self.note(IdentityPath::Ambiguous, read);
                KnownName::Several
            }
            // An exact hit or a miss reads the spelling's entries: an earlier
            // memory naming it, or giving it as an alias, conflicts.
            Some(found) => {
                self.read(read);
                KnownName::One(found)
            }
            None => {
                self.read(read);
                KnownName::Absent
            }
        };
        self.known.borrow_mut().insert(key, known);
        Some(known)
    }

    /// The entities of the individuals the memory's source context declares
    /// as taking part ([`brain_core::nodes::SourceContext::declared_actors`]),
    /// each with its declared spelling, as [`Self::declared_actor`] resolves
    /// it. A derived memory registers none.
    fn declared_actors(&self) -> Vec<ParticipantMention> {
        let Some(context) = self.input.source_context() else {
            return Vec::new();
        };
        if self.restating.is_some() {
            return Vec::new();
        }
        let mut mentions: Vec<ParticipantMention> = Vec::new();
        for (identity, agent_kind) in context.declared_actors() {
            let spelling = identity.name();
            let kind = agent_kind.and_then(|kind| EntityKind::new(kind.as_str()));
            if let Some(entity) = self.declared_actor(spelling, kind) {
                if !mentions.iter().any(|mention| mention.entity == entity) {
                    mentions.push(ParticipantMention {
                        entity,
                        spelling: spelling.to_owned(),
                    });
                }
            }
        }
        mentions
    }
}

impl OwnerAdmission<'_> {
    /// The entity of an individual the source context declares, spelled
    /// `spelling`, of the declared `kind`. A declared identity wins over name
    /// merging: an entity holding the spelling with another kind is not this
    /// individual, which is its own entity under its spelling qualified by its
    /// kind ([`kind_qualified_tag`]); the individual declared again resolves
    /// to that entity. Otherwise the actor resolves by its spelling to the one
    /// entity of any type holding it as a name or alias, else through the open
    /// type's resolution (an entity of its kind the name is a part of, or a
    /// new one staged with the declared kind). A spelling several entities
    /// hold names none.
    /// - Chat: "Jordan hired two engineers." names the organization Jordan;
    ///   a later turn by the declared person Jordan is a second entity.
    fn declared_actor(&self, spelling: &str, kind: Option<EntityKind>) -> Option<EntityId> {
        let qualified = match &kind {
            Some(kind) => {
                match kind_qualified_tag(self.keys, OPEN_ASSERTION_ENTITY_TYPE, spelling, kind) {
                    Ok(tag) => Some(tag),
                    Err(error) => {
                        self.error.set(Some(error.into()));
                        return None;
                    }
                }
            }
            None => None,
        };
        if let Some(tag) = qualified {
            if let Some(id) = self.qualified_holder(tag) {
                self.note(
                    IdentityPath::KindQualified,
                    [name_key(OPEN_ASSERTION_ENTITY_TYPE, tag)],
                );
                return Some(id);
            }
            self.read([name_key(OPEN_ASSERTION_ENTITY_TYPE, tag)]);
        }
        match self.known_name(spelling)? {
            KnownName::One((id, _)) => {
                match (qualified, self.holds_other_kind(id, kind.as_ref())) {
                    (Some(tag), true) => {
                        let read = name_tag_of(self.keys, OPEN_ASSERTION_ENTITY_TYPE, spelling)
                            .map(|plain| spelling_keys(OPEN_ASSERTION_ENTITY_TYPE, plain));
                        match read {
                            Ok(read) => self.note(
                                IdentityPath::KindQualified,
                                read.into_iter().chain([kind_key(id)]),
                            ),
                            Err(error) => {
                                self.error.set(Some(error.into()));
                                return None;
                            }
                        }
                        let qualifier = kind.clone();
                        self.stage_identity(
                            OPEN_ASSERTION_ENTITY_TYPE,
                            Ok(AssertionEntityResolution::Vacant { tag, spelling }),
                            kind,
                            (true, Naming::Proper),
                            qualifier,
                        )
                    }
                    (qualified, _) => {
                        // Binding the plain name read the kind the entity
                        // holds, which decided against a qualified entity.
                        if qualified.is_some() {
                            self.read([kind_key(id)]);
                        }
                        self.settle_kind(id, kind.as_ref());
                        Some(id)
                    }
                }
            }
            KnownName::Absent => self.resolve_spelling(
                OPEN_ASSERTION_ENTITY_TYPE,
                spelling,
                kind,
                true,
                Naming::Proper,
            ),
            KnownName::Several => None,
        }
    }

    /// The entity holding the kind-qualified identity tag `tag` of the open
    /// type: one this admission staged, else the space's live holder.
    fn qualified_holder(&self, tag: NameTag) -> Option<EntityId> {
        let staged = self
            .names
            .borrow()
            .get(&(OPEN_ASSERTION_ENTITY_TYPE, tag))
            .and_then(|staged| staged.first().map(|&(_, id)| id));
        if staged.is_some() {
            return staged;
        }
        let scope = self.input.scope();
        let holder =
            holder_of_tag(self.txn, scope, OPEN_ASSERTION_ENTITY_TYPE, tag).and_then(|holder| {
                Ok(match holder {
                    TagHolder::Direct(id) => Some(id),
                    TagHolder::Merged { into, .. } if live_entity_in(self.txn, scope, into)? => {
                        Some(into)
                    }
                    _ => None,
                })
            });
        holder.unwrap_or_else(|error| {
            self.error.set(Some(error));
            None
        })
    }

    /// Whether the entity `id` holds a kind other than `kind`: the kind it was
    /// staged with in this admission, else the kind the space holds for it.
    fn holds_other_kind(&self, id: EntityId, kind: Option<&EntityKind>) -> bool {
        let Some(kind) = kind else {
            return false;
        };
        if let Some(creation) = self.creations.borrow().get(&id) {
            return creation.kind.as_ref().is_some_and(|held| held != kind);
        }
        match entity_identity_get_inside_wtxn(self.txn, id) {
            Ok(row) => row
                .and_then(|row| row.kind)
                .is_some_and(|held| held != kind.as_str()),
            Err(error) => {
                self.error.set(Some(error.into()));
                false
            }
        }
    }

    /// The space's entity of `entity_type` holding `spelling` as its name, else
    /// the one live entity a memory recorded `spelling` for as another
    /// spelling ("T-12" for the entity named "Sensor T-12"), or a new one
    /// staged under it with `kind`, whatever kind the existing entity holds.
    /// Records the kind this memory's evidence gives the existing entity `id`
    /// as the memory's one vote for its kind; the first kind this memory
    /// gives it stands.
    fn settle_kind(&self, id: EntityId, kind: Option<&EntityKind>) {
        let Some(kind) = kind else {
            return;
        };
        if self.settled.borrow().contains_key(&id) {
            return;
        }
        match entity_identity_get_inside_wtxn(self.txn, id) {
            Ok(Some(row)) if row.merged_into_bytes.is_none() => {
                match row.kind.as_deref() {
                    None => {
                        self.note(IdentityPath::KindSettle, []);
                        self.trace.borrow_mut().write(kind_key(id));
                    }
                    // A vote for another kind may change the kind the
                    // entity holds, which later resolutions read.
                    Some(held) if held != kind.as_str() => {
                        self.trace.borrow_mut().write(kind_key(id));
                    }
                    Some(_) => {}
                }
                self.settled.borrow_mut().insert(id, kind.clone());
            }
            Ok(_) => {}
            Err(error) => self.error.set(Some(error.into())),
        }
    }

    /// The entity of `entity_type` and `kind` whose name or alias folds like
    /// `folded`, the fold of `spelling`: one this admission staged, else the
    /// one live entity of the space. A match reads the fold's entry as an
    /// alias would; a miss reads it too, so a concurrent creation of a name
    /// folding alike conflicts.
    fn folded_alike(
        &self,
        entity_type: EntityTypeId,
        kind: &EntityKind,
        spelling: &str,
        folded: &FoldedName,
    ) -> Result<Option<EntityId>, SpaceDerivationError> {
        let read = fold_key(self.keys, entity_type, folded)?;
        let staged = self
            .folds
            .borrow()
            .get(&(entity_type, kind.clone(), folded.clone()))
            .copied();
        if staged.is_some() {
            return Ok(staged);
        }
        let found = entity_folded_alike(
            self.txn,
            self.keys,
            self.input.scope(),
            entity_type,
            kind,
            spelling,
            folded,
        )?
        .filter(|&id| {
            self.restating
                .as_ref()
                .is_none_or(|bound| bound.contains(id))
        });
        match found {
            Some(_) => self.note(IdentityPath::Alias, [read]),
            None => self.read([read]),
        }
        Ok(found)
    }

    /// Records one resolution that took `path` and read the index entries
    /// `reads`.
    fn note(&self, path: IdentityPath, reads: impl IntoIterator<Item = ConflictKey>) {
        self.trace.borrow_mut().note(path, reads);
    }

    /// Records index entries a resolution by exact name or held kind read.
    fn read(&self, reads: impl IntoIterator<Item = ConflictKey>) {
        let mut trace = self.trace.borrow_mut();
        for key in reads {
            trace.read(key);
        }
    }

    /// Records the path of an existing entity of `entity_type` a spelling
    /// named other than by its own name, with the name entries the lookup
    /// read.
    fn note_named_by(&self, entity_type: EntityTypeId, by: NamedBy) {
        match by {
            NamedBy::Name => {}
            NamedBy::Alias(tag) => self.note(IdentityPath::Alias, spelling_keys(entity_type, tag)),
            NamedBy::Kind(tag) => {
                self.note(IdentityPath::KindQualified, spelling_keys(entity_type, tag))
            }
        }
    }

    fn resolve_spelling(
        &self,
        entity_type: EntityTypeId,
        spelling: &str,
        kind: Option<EntityKind>,
        sourced: bool,
        naming: Naming,
    ) -> Option<EntityId> {
        self.subject?;
        let scope = self.input.scope();
        let by_names = || {
            resolve_assertion_spelling(
                self.txn,
                self.keys,
                scope,
                entity_type,
                spelling,
                kind.as_ref(),
            )
            .map_err(SpaceDerivationError::from)
        };
        let resolved =
            tag_holder(self.txn, self.keys, scope, entity_type, spelling).and_then(|holder| {
                Ok(match holder {
                    TagHolder::Vacant => return by_names(),
                    TagHolder::Direct(id) => AssertionEntityResolution::Existing(id, NamedBy::Name),
                    TagHolder::Merged { into, .. } if live_entity_in(self.txn, scope, into)? => {
                        AssertionEntityResolution::Existing(
                            into,
                            NamedBy::Alias(name_tag_of(self.keys, entity_type, spelling)?),
                        )
                    }
                    TagHolder::Merged { .. } | TagHolder::Deleted => {
                        AssertionEntityResolution::Unresolved(Some(name_tag_of(
                            self.keys,
                            entity_type,
                            spelling,
                        )?))
                    }
                })
            });
        self.stage_identity(entity_type, resolved, kind, (sourced, naming), None)
    }

    fn resolve_identity(
        &self,
        entity_type: EntityTypeId,
        evidence: AssertionEntityEvidence,
        kind: Option<EntityKind>,
        sourced: bool,
        naming: Naming,
    ) -> Option<EntityId> {
        self.subject?;
        let resolved = resolve_assertion_entity(
            self.txn,
            self.keys,
            self.input,
            entity_type,
            evidence,
            kind.as_ref(),
        )
        .map_err(SpaceDerivationError::from);
        self.stage_identity(entity_type, resolved, kind, (sourced, naming), None)
    }

    /// The entity the evidence resolved to, or, when the name is vacant, the
    /// one entity of `kind` the spelling names a part of
    /// ([`entity_named_in_part`]), else a new one staged under the evidence's
    /// spelling and `kind`. A new entity a part of several names could
    /// designate carries those entities as merge candidates.
    ///
    /// A new entity needs typed evidence: a kind, a declared entity type, or
    /// a source agent the envelope names. A derived memory creates none and
    /// refers only to the entities its sources bound. Otherwise the referent
    /// stays unresolved and admission keeps its cited words. One name staged
    /// under several kinds stages one entity, which keeps the first kind.
    ///
    /// A description's vacant name of a kind resolves first to the one entity
    /// of its type and kind, staged here or live in the space, whose name or
    /// alias folds alike ([`FoldedName`]): "turtles" binds the `turtle`
    /// thing. A bare description ([`Naming::Bare`]) creates no person: "friend"
    /// with no holder stays its cited words.
    fn stage_identity(
        &self,
        entity_type: EntityTypeId,
        evidence: Result<AssertionEntityResolution<'_>, SpaceDerivationError>,
        kind: Option<EntityKind>,
        (sourced, naming): (bool, Naming),
        qualified_by: Option<EntityKind>,
    ) -> Option<EntityId> {
        match evidence {
            Ok(AssertionEntityResolution::Existing(id, by)) => {
                self.note_named_by(entity_type, by);
                let bound = self
                    .restating
                    .as_ref()
                    .is_none_or(|bound| bound.contains(id))
                    .then_some(id);
                if bound.is_some() {
                    self.settle_kind(id, kind.as_ref());
                }
                bound
            }
            Ok(AssertionEntityResolution::Several(tag)) => {
                self.note(IdentityPath::Ambiguous, spelling_keys(entity_type, tag));
                None
            }
            // A spelling naming a removed entity, or more than a merge
            // gathers, binds none; an earlier memory may still change what
            // it names.
            Ok(AssertionEntityResolution::Unresolved(tag)) => {
                if let Some(tag) = tag {
                    self.note(IdentityPath::Ambiguous, spelling_keys(entity_type, tag));
                }
                None
            }
            Ok(AssertionEntityResolution::Vacant { .. })
                if self.restating.is_some()
                    || !(sourced
                        || kind.is_some()
                        || entity_type != OPEN_ASSERTION_ENTITY_TYPE) =>
            {
                None
            }
            Ok(AssertionEntityResolution::Vacant { tag, spelling }) => {
                let staged = self
                    .names
                    .borrow()
                    .get(&(entity_type, tag))
                    .and_then(|staged| staged.first().map(|&(_, id)| id));
                if let Some(id) = staged {
                    if let Some(kind) = &kind {
                        if let Some(creation) = self.creations.borrow_mut().get_mut(&id) {
                            creation.kind.get_or_insert_with(|| kind.clone());
                        }
                        if let Some(held) = self
                            .names
                            .borrow_mut()
                            .get_mut(&(entity_type, tag))
                            .and_then(|staged| staged.iter_mut().find(|(_, held)| *held == id))
                        {
                            held.0.get_or_insert_with(|| kind.clone());
                        }
                    }
                    return Some(id);
                }
                let folded = kind
                    .as_ref()
                    .filter(|_| naming.folds_number() && qualified_by.is_none())
                    .and_then(|kind| Some((kind, FoldedName::of(spelling)?)));
                if let Some((kind, folded)) = &folded {
                    match self.folded_alike(entity_type, kind, spelling, folded) {
                        Ok(Some(id)) => {
                            self.settle_kind(id, Some(*kind));
                            return Some(id);
                        }
                        Ok(None) => {}
                        Err(error) => {
                            self.error.set(Some(error));
                            return None;
                        }
                    }
                }
                if kind.as_ref().is_some_and(EntityKind::is_person) && !naming.creates_person() {
                    return None;
                }
                let words = match &kind {
                    Some(_) => match word_keys(self.keys, entity_type, spelling) {
                        Ok(words) => words,
                        Err(error) => {
                            self.error.set(Some(error.into()));
                            return None;
                        }
                    },
                    None => Vec::new(),
                };
                let candidates = match &kind {
                    Some(kind) => match entity_named_in_part(
                        self.txn,
                        self.keys,
                        self.input.scope(),
                        entity_type,
                        kind,
                        spelling,
                    ) {
                        Ok(PartialName::One(id)) => {
                            self.note(IdentityPath::PartialName, words);
                            return Some(id);
                        }
                        Ok(PartialName::Several(candidates)) => {
                            self.note(IdentityPath::PartialName, words);
                            candidates
                        }
                        Ok(PartialName::None) => {
                            self.note(IdentityPath::PartialNameMiss, words);
                            Vec::new()
                        }
                        Err(error) => {
                            self.error.set(Some(error.into()));
                            return None;
                        }
                    },
                    None => Vec::new(),
                };
                let mut hash = blake3::Hasher::new_derive_key("brain:assertion-entity");
                hash.update(self.input.identity().generation().as_bytes());
                hash.update(&entity_type.raw().to_le_bytes());
                hash.update(&tag);
                let mut bytes = [0; 16];
                hash.finalize_xof().fill(&mut bytes);
                let id = EntityId::from_bytes(bytes);
                self.known.borrow_mut().clear();
                self.creations.borrow_mut().insert(
                    id,
                    EntityCreation {
                        entity_type,
                        spelling: spelling.to_owned(),
                        kind: kind.clone(),
                        qualified_by,
                        candidates,
                    },
                );
                if let Some((kind, folded)) = folded {
                    self.folds
                        .borrow_mut()
                        .entry((entity_type, kind.clone(), folded))
                        .or_insert(id);
                }
                self.names
                    .borrow_mut()
                    .entry((entity_type, tag))
                    .or_default()
                    .push((kind, id));
                Some(id)
            }
            Err(error) => {
                self.error.set(Some(error));
                None
            }
        }
    }
}

fn discard_fact_links(
    candidate: &mut AssertionCandidate,
    faults: Vec<(FactLinkKind, CandidateRef)>,
    diagnostics: &mut Vec<AdmissionDiagnostic>,
) {
    let ordinal = candidate.id();
    for (kind, target) in faults {
        let previous = diagnostics.len();
        diagnostics.extend(
            candidate
                .fact_link_paths(kind, target)
                .map(|(author, path)| AdmissionDiagnostic {
                    ordinal: link_author(ordinal, author),
                    kind: AdmissionDiagnosticKind::InvalidFactLink,
                    path: Some(path),
                }),
        );
        if diagnostics.len() == previous {
            diagnostics.push(AdmissionDiagnostic {
                ordinal,
                kind: AdmissionDiagnosticKind::InvalidFactLink,
                path: None,
            });
        }
        candidate.discard_fact_link(kind, target);
    }
}

fn link_author(parent: u32, author: Option<CandidateRef>) -> u32 {
    match author {
        Some(CandidateRef::Local(child)) => child,
        _ => parent,
    }
}

/// Whether `assertion`, a fact of a derived memory, denies values none of
/// which a source statement denies. A fact denying no value is not judged.
fn denies_unsourced(
    claims: &restatement::SourceClaims,
    assertion: &brain_core::nodes::Assertion,
    text: &str,
) -> bool {
    if assertion.polarity() != brain_core::nodes::Polarity::Negative {
        return false;
    }
    let values = assertion_projection::value_forms(assertion, text);
    !values.is_empty() && !claims.denies_any(&values)
}

impl SpaceDerivation {
    /// Prepare the canonical rows and resolved effects against the owner's pinned vocabulary.
    pub fn prepare_assertions(
        txn: &StatementWriteTransaction,
        keys: &dyn EntityKeys,
        vocabulary: &ActiveVocabulary,
        input: AdmissionInput<'_>,
        source_types: &dyn Fn(CandidateSourceRole) -> Option<EntityTypeId>,
    ) -> Result<PreparedAssertionSet, SpaceDerivationError> {
        let scope = input.scope();
        let source = active_memory(txn, scope, input.key().memory_id())?
            .ok_or(OwnerRefusal::SourceNotActive)?;
        if source.encoded_at_lsn != input.source_revision() {
            return Err(OwnerRefusal::StaleSourceRevision.into());
        }
        let source_bytes = open_source_text(txn, keys, input.key().memory_id())?
            .ok_or(OwnerRefusal::SourceNotActive)?;
        let text = source_str(&source_bytes)?;
        let source_context = source
            .open_source_context(Some(keys), text)
            .map_err(citation_text_error)?;
        let derived = brain_core::nodes::derivation_text(text, source_context.as_ref());
        if *derived != *input.text() || source_context.as_ref() != input.source_context() {
            return Err(OwnerRefusal::StaleSourceRevision.into());
        }
        if vocabulary.schema().schema_generation_id() != input.schema_generation_id() {
            return Err(OwnerRefusal::StaleSchemaGeneration.into());
        }
        check_active_schema(txn, input.schema().schema_generation_id())?;
        let source_claims =
            restatement::SourceClaims::load(txn, scope, input.key().memory_id(), &source)?;
        let mut resolver = OwnerAdmission {
            txn,
            keys,
            input: &input,
            vocabulary,
            source_types,
            subject: source.subject(),
            finding_types: BTreeMap::new(),
            creations: RefCell::default(),
            settled: RefCell::default(),
            names: RefCell::default(),
            folds: RefCell::default(),
            known: RefCell::default(),
            restating: source_claims
                .as_ref()
                .map(restatement::SourceClaims::entities),
            trace: RefCell::new(ResolutionTrace::new(MAX_RESULT_KEYS)),
            error: Cell::default(),
        };
        let labels = input.schema().detection_labels();
        for finding in input.findings().as_slice() {
            let Some(entity_type) = labels
                .get(finding.label)
                .and_then(|label| label.entity_type)
            else {
                continue;
            };
            resolver
                .finding_types
                .entry((finding.span.start(), finding.span.end()))
                .and_modify(|current| {
                    if *current != Some(entity_type) {
                        *current = None;
                    }
                })
                .or_insert(Some(entity_type));
        }
        let bindings = AdmissionBindings::new(&input, &resolver);
        let candidates = input.composed().as_slice();
        let key = input.key();
        let schema = input.schema().schema_generation_id();
        let mut bound = BTreeMap::new();
        let mut outcomes = Vec::with_capacity(candidates.len());
        let mut diagnostics = Vec::new();
        let mut repaired = BTreeMap::new();
        let mut link_diagnostics = Vec::new();
        let mut admission_refusals = Vec::new();
        for row in candidates {
            let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                continue;
            };
            if candidate.noun_phrase().is_some_and(|arguments| {
                !arguments.joins_named_referents(|argument| {
                    names_known_entity(input.text(), argument, &resolver)
                })
            }) {
                let path = FactFieldPath::of_ordinal(
                    row.ordinal,
                    &[FactPathSegment::Field(FactField::Quote)],
                )
                .map_err(|_| {
                    OwnerRefusal::from(DerivationError::AssertionMembership(row.ordinal))
                })?;
                admission_refusals.push((
                    row.ordinal,
                    ComposeRefusal::new(ComposeReason::NounPhraseDecomposition, path),
                ));
                continue;
            }
            let mut faults: Vec<_> = candidate
                .fact_link_targets()
                .filter(|&(_, target)| bindings.reference(target).is_err())
                .collect();
            faults.sort_unstable();
            faults.dedup();
            let mut repair_diagnostics = Vec::new();
            let candidate = if faults.is_empty() {
                candidate
            } else {
                let mut copy = candidate.clone();
                discard_fact_links(&mut copy, faults, &mut repair_diagnostics);
                repaired.entry(row.ordinal).or_insert(copy)
            };
            match bindings.bind_candidate(row.ordinal, candidate) {
                Ok(candidate)
                    if source_claims.as_ref().is_some_and(|claims| {
                        denies_unsourced(claims, candidate.assertion(), input.text())
                    }) =>
                {
                    let path = FactFieldPath::of_ordinal(
                        row.ordinal,
                        &[FactPathSegment::Field(FactField::Polarity)],
                    )
                    .map_err(|_| {
                        OwnerRefusal::from(DerivationError::AssertionMembership(row.ordinal))
                    })?;
                    admission_refusals.push((
                        row.ordinal,
                        ComposeRefusal::new(ComposeReason::UnsourcedDenial, path),
                    ));
                }
                Ok(candidate) => {
                    link_diagnostics.extend(repair_diagnostics);
                    if candidate.assertion().id() != row.ordinal {
                        return Err(OwnerRefusal::from(DerivationError::AssertionMembership(
                            row.ordinal,
                        ))
                        .into());
                    }
                    if bound.insert(row.ordinal, candidate).is_some() {
                        return Err(OwnerRefusal::from(DerivationError::DuplicateOrdinal(
                            row.ordinal,
                        ))
                        .into());
                    }
                }
                Err(reason) => {
                    if let Some(path) = candidate.references().find_map(|target| {
                        (bindings.reference(target) == Err(reason))
                            .then(|| candidate.reference_path(target))
                            .flatten()
                    }) {
                        diagnostics.push(AdmissionDiagnostic {
                            ordinal: row.ordinal,
                            kind: AdmissionDiagnosticKind::InvalidFactLink,
                            path: Some(path),
                        });
                    }
                    outcomes.push(AdmitReceiptRow {
                        ordinal: row.ordinal,
                        disposition: AdmissionDisposition::Dropped(reason),
                    });
                }
            }
        }
        if let Some(error) = resolver.error.take() {
            return Err(error);
        }
        let times = ValidatedCandidateGraph::for_admission(
            key,
            schema,
            bound.values().map(|row| row.assertion()),
        )
        .map_err(OwnerRefusal::from)?
        .resolve_times();
        for (ordinal, time) in times {
            let disposition = match time {
                Ok(time) => {
                    if let Some(kind) = unresolved_anchor(bound[&ordinal].assertion(), time) {
                        diagnostics.push(AdmissionDiagnostic {
                            ordinal,
                            kind,
                            path: None,
                        });
                    }
                    AdmissionDisposition::Admitted(key.assertion_id(ordinal))
                }
                Err(fault) => {
                    let index = candidates
                        .binary_search_by_key(&ordinal, |row| row.ordinal)
                        .expect("bound assertion has a candidate");
                    let CandidateOutcome::Decoded(candidate) = &candidates[index].outcome else {
                        unreachable!("bound candidate was decoded")
                    };
                    if let Some(path) = candidate.references().find_map(|target| {
                        (bindings.reference(target) == Ok(fault.target()))
                            .then(|| candidate.reference_path(target))
                            .flatten()
                    }) {
                        diagnostics.push(AdmissionDiagnostic {
                            ordinal,
                            kind: AdmissionDiagnosticKind::InvalidFactLink,
                            path: Some(path),
                        });
                    }
                    bound.remove(&ordinal);
                    AdmissionDisposition::Dropped(fault.reason())
                }
            };
            outcomes.push(AdmitReceiptRow {
                ordinal,
                disposition,
            });
        }
        let invalid =
            admission_graph::invalid_fact_links(key, bound.values().map(|row| row.assertion()));
        for chunk in invalid.chunk_by(|left, right| left.0 == right.0) {
            let ordinal = chunk[0].0;
            let index = candidates
                .binary_search_by_key(&ordinal, |row| row.ordinal)
                .expect("bound assertion has a candidate");
            let CandidateOutcome::Decoded(original) = &candidates[index].outcome else {
                unreachable!("bound candidate was decoded");
            };
            let mut candidate = repaired
                .remove(&ordinal)
                .unwrap_or_else(|| original.clone());
            let mut faults: Vec<_> = candidate
                .fact_link_targets()
                .filter(|&(kind, target)| {
                    bindings
                        .reference(target)
                        .is_ok_and(|id| chunk.binary_search(&(ordinal, kind, id)).is_ok())
                })
                .collect();
            faults.sort_unstable();
            faults.dedup();
            discard_fact_links(&mut candidate, faults, &mut link_diagnostics);
            let replacement = bindings
                .bind_candidate(ordinal, &candidate)
                .map_err(|reason| OwnerRefusal::Projection { ordinal, reason })?;
            bound.insert(ordinal, replacement);
        }
        if let Some(error) = resolver.error.take() {
            return Err(error);
        }
        let mut nested = nested_ordinals(
            candidates
                .iter()
                .filter(|row| {
                    matches!(&row.outcome, CandidateOutcome::Decoded(candidate) if candidate.explicitly_nested())
                })
                .map(|row| row.ordinal),
            bound.iter().flat_map(|(&ordinal, row)| {
                admission_graph::proposition_links(ordinal, row.assertion(), |child| {
                    bound.get(&child).map(|child| child.assertion())
                })
            }),
        );
        for row in candidates {
            let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                continue;
            };
            if let Some(admitted) = bound.get_mut(&row.ordinal) {
                // An independently supported fact is published on its own when its embedding link is lost.
                admitted.set_nested(nested.remove(&row.ordinal));
            } else {
                // An inverse link belongs to the child that authored it.
                for (kind, target) in candidate.fact_link_targets() {
                    for (author, path) in candidate.fact_link_paths(kind, target) {
                        if let Some(CandidateRef::Local(ordinal)) = author {
                            link_diagnostics.push(AdmissionDiagnostic {
                                ordinal,
                                kind: AdmissionDiagnosticKind::InvalidFactLink,
                                path: Some(path),
                            });
                        }
                    }
                }
            }
        }
        diagnostics.extend(
            link_diagnostics
                .into_iter()
                .filter(|row| bound.contains_key(&row.ordinal)),
        );
        let candidates: Vec<_> = bound.into_values().collect();
        let participants = resolver.declared_actors();
        if let Some(error) = resolver.error.take() {
            return Err(error);
        }
        let effects = project_assertions(
            &input,
            HoldsPredicate::resolve_for_write(txn)?,
            &candidates,
            &participants,
            StagedEntities::new(&resolver.creations.borrow(), &resolver.settled.borrow()),
            ASSERTION_LIMITS.max_bytes,
        )?;
        let mut assertions = Vec::with_capacity(candidates.len());
        let mut downgrades = Vec::new();
        for candidate in candidates {
            let (assertion, slots, binding_diagnostics) = candidate.into_parts();
            assertions.push(assertion);
            downgrades.extend(slots);
            diagnostics.extend(binding_diagnostics);
        }
        let receipt = receipts::complete_admission(
            input.findings(),
            input.composed(),
            &admission_refusals,
            outcomes,
            downgrades,
            diagnostics,
        )
        .map_err(OwnerRefusal::from)?;
        let rows = AssertionSetRows::new(
            key,
            input.source_revision(),
            input.schema().schema_generation_id(),
            assertions,
            receipt,
        )
        .map_err(OwnerRefusal::from)?;
        let ticket = schema_ticket_for_attempt(
            txn,
            input.identity(),
            input.namespace(),
            key.memory_id(),
            rows.schema_generation_id(),
            rows.source_revision(),
        )?
        .filter(|ticket| ticket.target() == rows.schema_generation_id());
        let trace = resolver.trace.into_inner();
        let paths = trace.paths();
        let prepared = prepare_set(rows, effects, ticket)?.with_resolution_trace(trace);
        record_identity_paths(key.memory_id(), paths);
        Ok(prepared)
    }
}

/// Counts the identity paths one prepared result took and traces them when
/// any resolution took a path other than the exact name.
fn record_identity_paths(memory: brain_core::MemoryId, paths: IdentityPaths) {
    paths.record();
    if !paths.order_sensitive() {
        return;
    }
    tracing::debug!(
        target: "brain_ops::write_trace",
        memory_id = %format_args!("{:032x}", u128::from(memory)),
        non_exact = paths.non_exact(),
        partial_name = paths.count(IdentityPath::PartialName),
        partial_name_miss = paths.count(IdentityPath::PartialNameMiss),
        alias = paths.count(IdentityPath::Alias),
        ambiguous = paths.count(IdentityPath::Ambiguous),
        kind_qualified = paths.count(IdentityPath::KindQualified),
        kind_settle = paths.count(IdentityPath::KindSettle),
        "write: identity resolved other than by exact name"
    );
}

fn unresolved_anchor(
    assertion: &brain_core::nodes::Assertion,
    bounds: Option<AssertionTimeBounds>,
) -> Option<AdmissionDiagnosticKind> {
    assertion.time()?.anchor()?;
    let bounds = bounds?;
    matches!(
        (bounds.start(), bounds.end()),
        (
            AssertionTimeBound::Unknown | AssertionTimeBound::Unresolved,
            _
        ) | (
            _,
            AssertionTimeBound::Unknown | AssertionTimeBound::Unresolved
        )
    )
    .then_some(AdmissionDiagnosticKind::UnresolvedTimeAnchor)
}
