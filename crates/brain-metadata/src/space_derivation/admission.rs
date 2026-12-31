//! Admission of one memory's composed facts against the owner's pinned vocabulary and
//! the space's live entities: every spelling resolves to one entity, is staged as a new
//! one, or is refused.

use std::cell::{Cell, RefCell};

use brain_core::conflict_key::{ConflictKey, ResolutionTrace};
use brain_core::derivation_timing::{IdentityPath, IdentityPaths};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use brain_core::nodes::assertion_derivation::{
    nested_ordinals, AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition,
    AdmitReceiptRow, AssertionCandidate, AssertionSetRows, CandidateOutcome, CandidateRef,
    CandidateSourceRole, ComposeReason, ComposeRefusal, DerivationError, DetectionLabelId,
    FactField, FactFieldPath, FactLinkKind, FactPathSegment, LabelGroupKind, ReferentKey,
};
use brain_core::nodes::{AssertionEntityType, AssertionTimeBound, AssertionTimeBounds, EntityKind};
use brain_core::{EntityId, EntityTypeId, PredicateId};

use crate::assertion_ports::{prepare_set, AdmissionInput, OwnerRefusal, PreparedAssertionSet};
use crate::entity::descriptions::{description_holder, DescriptionHolder};
use crate::entity::duplicates::live_survivor;
use crate::entity::merge::{confirmed_name_holders, NameHolders};
use crate::entity::ops::EntityOpError;
use crate::entity::ops::{
    described_tag, entity_identity_get_inside_wtxn, kind_qualified_tag, name_tag_of,
    normalize_name, resolve_assertion_entity, resolve_assertion_spelling, speaker_group_tag,
    AssertionEntityEvidence, AssertionEntityResolution, NamedBy, OPEN_ASSERTION_ENTITY_TYPE,
};
use crate::entity::partial_names::{entity_named_in_part, PartialName};
use crate::entity::rotation::TagSnapshot;
use crate::entity::stated_aliases::{stated_holder, StatedHolder};
use crate::open_reference::OpenReferenceKey;
use crate::schema::declared::{ActiveVocabulary, PredicateMatch};
use crate::sets::HoldsPredicate;
use crate::tables::entity::{EntityRole, EntityStanding, ENTITY_BY_NAME_TAG_TABLE};
use crate::tables::entity_mention::{EntityKeys, NameTag, SubjectId, TagGeneration};
use crate::StatementWriteTransaction;
use redb::ReadableTable;

use super::admission_bind::{
    names_known_entity, AdmissionBindings, AdmissionResolver, EntityEvidence, Naming,
    ResolvedEntity,
};
use super::admission_graph::ValidatedCandidateGraph;
use super::assertion_projection::{
    project_assertions, EntityCreation, GroupCreation, OpenCreation, OpenKeyWords,
    ParticipantMention, StagedEntities,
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

/// What an unscoped description names among the confirmed entities holding
/// its words as a name.
enum ConfirmedName {
    Absent,
    One(EntityId, Option<EntityTypeId>),
    Several(Vec<EntityId>),
}

/// What a spelling binds through the spellings memories stated.
#[derive(Clone, Copy)]
enum Stated {
    /// No binding stated spelling holds it.
    Absent,
    /// The one live entity holding it.
    Bound(KnownEntity),
    /// Several live entities hold it: it binds none and creates none.
    Ambiguous,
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
    /// The tag generation `txn` keys the space under; every tag this
    /// admission computes is computed under it.
    generation: TagGeneration,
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
    /// The declared type of each entity a stated spelling bound, which may
    /// differ from the type the mention proposed.
    stated: RefCell<BTreeMap<EntityId, Option<EntityTypeId>>>,
    /// Existing open entities this memory's typed evidence named: each is
    /// confirmed when its mention is written.
    confirmations: RefCell<BTreeSet<EntityId>>,
    /// The entities agents of the memory's source resolved to: each is
    /// recorded as a source agent when its mention is written.
    source_agents: RefCell<BTreeSet<EntityId>>,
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
        // The kind of the entity a fact's words name: the kind the source
        // declares, else the kind a typed fact gives it, else none. A
        // detector label is never a kind: a detected span carries the kind
        // the composer proposed for it, and a source agent the kind its
        // source declares for the creator, so a source agent is never
        // presumed a person.
        let kind = match &evidence {
            EntityEvidence::Finding(_) => proposed_type
                .and_then(|proposed| labels.referent_keyed(proposed.base_form()))
                .and_then(kind_of),
            EntityEvidence::Named { label, .. } => label.and_then(kind_of),
            EntityEvidence::Source { role, .. } => (*role == CandidateSourceRole::Creator)
                .then(|| input.source_context()?.creator_kind())
                .flatten()
                .and_then(|kind| EntityKind::new(kind.as_str())),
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
                let source_type = (self.source_types)(role)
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
                    .or_else(|| proposed_type.map(|_| OPEN_ASSERTION_ENTITY_TYPE));
                let entity_type = source_type?;
                let id = self.resolve_spelling(entity_type, identity, kind, true, naming);
                if let Some(id) = id {
                    self.source_agents.borrow_mut().insert(id);
                }
                (id, entity_type)
            }
        };
        let id = id?;
        let declared_type = match self.stated.borrow().get(&id) {
            Some(held) => *held,
            None => (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type),
        };
        Some(ResolvedEntity { id, declared_type })
    }

    /// The entity a described or open referent resolves to. A name key
    /// resolves by name, confirmed alias or single-holder stated alias; a
    /// description key, scoped to `anchor`, resolves to the one live
    /// confirmed entity holding it, and an unscoped description no confirmed
    /// entity holds resolves to the one confirmed entity holding its words
    /// as a name, several such entities leaving it open for review with
    /// them ([`Self::confirmed_name`]). Otherwise the referent is the open
    /// entity under its key: the one the space already holds, or one staged
    /// here, displayed by `words`. A key several confirmed entities
    /// hold stages the open entity with them for review: a name several
    /// entities hold as a name, a confirmed alias or a single-holder stated
    /// alias, or a description several entities hold for the same anchor. A
    /// derived memory stages none.
    fn resolve_referent(
        &self,
        key: &ReferentKey,
        words: &str,
        anchor: Option<EntityId>,
    ) -> Option<ResolvedEntity> {
        self.subject?;
        if words.len() > MAX_SLOT_SPAN_BYTES {
            return None;
        }
        let (opening, ambiguous_with) = match key {
            ReferentKey::Name { name, .. } => match self.known_name(name)? {
                KnownName::One((id, declared_type)) => {
                    return self
                        .restating
                        .as_ref()
                        .is_none_or(|bound| bound.contains(id))
                        .then_some(ResolvedEntity { id, declared_type });
                }
                KnownName::Absent => (OpenKeyWords::Name(name.to_string()), Vec::new()),
                KnownName::Several => (
                    OpenKeyWords::Name(name.to_string()),
                    self.name_holders(name)?,
                ),
            },
            ReferentKey::Description(description) => {
                let tag = match OpenReferenceKey::anchored_description(
                    self.keys,
                    self.generation,
                    description,
                    anchor,
                ) {
                    Ok(Some(key)) => key.tag(),
                    Ok(None) => return None,
                    Err(error) => {
                        self.error.set(Some(SpaceDerivationError::from(
                            crate::entity::ops::EntityOpError::from(error),
                        )));
                        return None;
                    }
                };
                match description_holder(self.txn, self.input.scope(), tag) {
                    Ok(DescriptionHolder::One(id)) => {
                        return self
                            .restating
                            .as_ref()
                            .is_none_or(|bound| bound.contains(id))
                            .then(|| ResolvedEntity {
                                id,
                                declared_type: self.declared_type_of(id),
                            });
                    }
                    Ok(DescriptionHolder::Several(holders)) => {
                        self.note(IdentityPath::Ambiguous, []);
                        (
                            OpenKeyWords::Description {
                                words: description.to_string(),
                                anchor,
                            },
                            holders,
                        )
                    }
                    Ok(DescriptionHolder::Absent) if anchor.is_none() => {
                        match self.confirmed_name(description)? {
                            ConfirmedName::One(id, declared_type) => {
                                return self
                                    .restating
                                    .as_ref()
                                    .is_none_or(|bound| bound.contains(id))
                                    .then_some(ResolvedEntity { id, declared_type });
                            }
                            ConfirmedName::Several(holders) => (
                                OpenKeyWords::Description {
                                    words: description.to_string(),
                                    anchor,
                                },
                                holders,
                            ),
                            ConfirmedName::Absent => (
                                OpenKeyWords::Description {
                                    words: description.to_string(),
                                    anchor,
                                },
                                Vec::new(),
                            ),
                        }
                    }
                    Ok(DescriptionHolder::Absent | DescriptionHolder::Crowded) => (
                        OpenKeyWords::Description {
                            words: description.to_string(),
                            anchor,
                        },
                        Vec::new(),
                    ),
                    Err(error) => {
                        self.error.set(Some(error.into()));
                        return None;
                    }
                }
            }
        };
        let id = self.stage_open(opening, words, ambiguous_with)?;
        Some(ResolvedEntity {
            id,
            declared_type: None,
        })
    }

    /// The group `speaker` speaks for under `description`: the live entity
    /// the space holds under its identity tag (or the survivor it merged
    /// into), else the one this admission staged, else a new confirmed group,
    /// of no kind, staged with `words` as its display name. A derived memory
    /// stages none.
    fn resolve_group(
        &self,
        speaker: EntityId,
        description: Option<&str>,
        words: &str,
    ) -> Option<ResolvedEntity> {
        self.subject?;
        if words.len() > MAX_SLOT_SPAN_BYTES {
            return None;
        }
        let tag = match speaker_group_tag(self.keys, self.generation, speaker, description) {
            Ok(tag) => tag,
            Err(error) => {
                self.error.set(Some(error.into()));
                return None;
            }
        };
        let id = self.stage_tagged(tag, |_| EntityCreation {
            entity_type: OPEN_ASSERTION_ENTITY_TYPE,
            spelling: words.to_owned(),
            kind: None,
            qualified_by: None,
            candidates: Vec::new(),
            opening: None,
            group: Some(GroupCreation {
                speaker,
                description: description.map(str::to_owned),
            }),
            source_agent: false,
        })?;
        Some(ResolvedEntity {
            id,
            declared_type: None,
        })
    }

    /// Whether `id` is a group: staged or held as a speaker's group, which
    /// carries no kind, or a declared organization.
    fn is_group(&self, id: EntityId) -> bool {
        if let Some(creation) = self.creations.borrow().get(&id) {
            return creation.group.is_some()
                || creation
                    .kind
                    .as_ref()
                    .is_some_and(EntityKind::is_organization);
        }
        match entity_identity_get_inside_wtxn(self.txn, id) {
            Ok(row) => row.is_some_and(|row| {
                matches!(row.role(), EntityRole::SpeakerGroup(_))
                    || row.kind().is_some_and(|kind| kind.is_organization())
            }),
            Err(error) => {
                self.error.set(Some(error.into()));
                false
            }
        }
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
    /// The open entity under `key`: the live entity the space holds under
    /// its open identity tag (or the survivor it merged into), else the one
    /// this admission staged, else a new one staged and displayed by
    /// `words`. A derived memory stages none.
    fn stage_open(
        &self,
        key: OpenKeyWords,
        words: &str,
        ambiguous_with: Vec<EntityId>,
    ) -> Option<EntityId> {
        let tag = match &key {
            OpenKeyWords::Name(name) => {
                name_tag_of(self.keys, self.generation, OPEN_ASSERTION_ENTITY_TYPE, name)
            }
            OpenKeyWords::Description { words, anchor } => described_tag(
                self.keys,
                self.generation,
                OPEN_ASSERTION_ENTITY_TYPE,
                words,
                *anchor,
            ),
        };
        let tag = match tag {
            Ok(tag) => tag,
            Err(error) => {
                self.error.set(Some(error.into()));
                return None;
            }
        };
        self.stage_tagged(tag, |_| EntityCreation {
            entity_type: OPEN_ASSERTION_ENTITY_TYPE,
            spelling: words.into(),
            kind: None,
            qualified_by: None,
            candidates: Vec::new(),
            opening: Some(OpenCreation {
                key,
                ambiguous_with,
            }),
            group: None,
            source_agent: false,
        })
    }

    /// The entity of the open type holding the identity tag `tag`: the live
    /// entity the space holds under it (or the survivor it merged into),
    /// else the one this admission staged, else a new one staged as
    /// `creation` describes. A derived memory stages none and binds only an
    /// entity its sources bound.
    fn stage_tagged(
        &self,
        tag: NameTag,
        creation: impl FnOnce(EntityId) -> EntityCreation,
    ) -> Option<EntityId> {
        self.read([name_key(OPEN_ASSERTION_ENTITY_TYPE, tag)]);
        let scope = self.input.scope();
        let held = self
            .txn
            .open_table(ENTITY_BY_NAME_TAG_TABLE)
            .and_then(|table| {
                Ok(table
                    .get((
                        scope.namespace_id,
                        scope.space_id_bytes,
                        OPEN_ASSERTION_ENTITY_TYPE.raw(),
                        tag,
                    ))?
                    .map(|held| EntityId::from(held.value())))
            });
        let held = match held {
            Ok(held) => held,
            Err(error) => {
                self.error.set(Some(SpaceDerivationError::from(
                    crate::entity::ops::EntityOpError::from(error),
                )));
                return None;
            }
        };
        if let Some(held) = held {
            return match live_survivor(self.txn, scope, held) {
                Ok(Some(live)) => self
                    .restating
                    .as_ref()
                    .is_none_or(|bound| bound.contains(live))
                    .then_some(live),
                Ok(None) => None,
                Err(error) => {
                    self.error.set(Some(error.into()));
                    None
                }
            };
        }
        if self.restating.is_some() {
            return None;
        }
        if let Some(&(_, id)) = self
            .names
            .borrow()
            .get(&(OPEN_ASSERTION_ENTITY_TYPE, tag))
            .and_then(|staged| staged.first())
        {
            return Some(id);
        }
        let mut hash = blake3::Hasher::new_derive_key("brain:assertion-entity");
        hash.update(self.input.identity().generation().as_bytes());
        hash.update(&OPEN_ASSERTION_ENTITY_TYPE.raw().to_le_bytes());
        hash.update(&tag);
        let mut bytes = [0; 16];
        hash.finalize_xof().fill(&mut bytes);
        let id = EntityId::from_bytes(bytes);
        self.known.borrow_mut().clear();
        self.creations.borrow_mut().insert(id, creation(id));
        self.names
            .borrow_mut()
            .entry((OPEN_ASSERTION_ENTITY_TYPE, tag))
            .or_default()
            .push((None, id));
        Some(id)
    }

    /// What the unscoped description `words` names as a name: the one
    /// confirmed entity, live or staged here, holding the words as a name, a
    /// confirmed alias or a single-holder stated alias; the confirmed
    /// holders when several hold them; none when no confirmed entity does.
    /// An open entity holding the words is no holder. `None` for a store
    /// fault, which is kept for the admission to return.
    fn confirmed_name(&self, words: &str) -> Option<ConfirmedName> {
        Some(match self.known_name(words)? {
            KnownName::One((id, declared_type)) => {
                let confirmed = match self.creations.borrow().get(&id) {
                    Some(creation) => creation.opening.is_none(),
                    None => match entity_identity_get_inside_wtxn(self.txn, id) {
                        Ok(row) => {
                            row.is_some_and(|row| row.standing() == EntityStanding::Confirmed)
                        }
                        Err(error) => {
                            self.error.set(Some(error.into()));
                            return None;
                        }
                    },
                };
                if confirmed {
                    ConfirmedName::One(id, declared_type)
                } else {
                    ConfirmedName::Absent
                }
            }
            KnownName::Several => match self.name_holders(words)?.as_slice() {
                [] => ConfirmedName::Absent,
                holders => ConfirmedName::Several(holders.to_vec()),
            },
            KnownName::Absent => ConfirmedName::Absent,
        })
    }

    /// The live confirmed entities holding `name` as a name, a confirmed
    /// alias or a single-holder stated alias, each proposed for review with
    /// an open entity the name keeps; none when more hold it than a lookup
    /// reads. `None` for a store fault, which is kept for the admission to
    /// return.
    fn name_holders(&self, name: &str) -> Option<Vec<EntityId>> {
        let key = match OpenReferenceKey::name(self.keys, self.generation, name) {
            Ok(Some(key)) => key,
            Ok(None) => return Some(Vec::new()),
            Err(error) => {
                self.error.set(Some(SpaceDerivationError::from(
                    crate::entity::ops::EntityOpError::from(error),
                )));
                return None;
            }
        };
        match confirmed_name_holders(self.txn, self.input.scope(), key) {
            Ok(NameHolders::Holders(holders)) => Some(
                holders
                    .into_iter()
                    .filter(|id| {
                        self.restating
                            .as_ref()
                            .is_none_or(|bound| bound.contains(*id))
                    })
                    .collect(),
            ),
            Ok(NameHolders::Crowded) => Some(Vec::new()),
            Err(error) => {
                self.error.set(Some(error.into()));
                None
            }
        }
    }

    /// Marks the existing entity `id` for confirmation when it is open.
    fn confirm_if_open(&self, id: EntityId) {
        match entity_identity_get_inside_wtxn(self.txn, id) {
            Ok(Some(row)) if row.standing() == EntityStanding::Open => {
                self.confirmations.borrow_mut().insert(id);
            }
            Ok(_) => {}
            Err(error) => self.error.set(Some(error.into())),
        }
    }

    /// The declared type of the existing entity `id`; `None` for the open
    /// type or an absent row.
    fn declared_type_of(&self, id: EntityId) -> Option<EntityTypeId> {
        match entity_identity_get_inside_wtxn(self.txn, id) {
            Ok(row) => row
                .map(|row| row.entity_type())
                .filter(|entity_type| *entity_type != OPEN_ASSERTION_ENTITY_TYPE),
            Err(error) => {
                self.error.set(Some(error.into()));
                None
            }
        }
    }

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
            let staged: Vec<EntityId> =
                match name_tag_of(self.keys, self.generation, entity_type, spelling) {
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
                match self.stated_alias(spelling) {
                    Stated::Bound(found) => KnownName::One(found),
                    Stated::Ambiguous => KnownName::Several,
                    Stated::Absent => KnownName::Absent,
                }
            }
        };
        self.known.borrow_mut().insert(key, known);
        Some(known)
    }

    /// What `spelling` binds through the spellings memories stated
    /// ([`crate::entity::stated_aliases`]) under the single-holder rule: the
    /// one live entity holding it, with its declared type, or none when
    /// several hold it. A derived memory binds only an entity its sources
    /// bound. A store fault binds none and is kept for the admission to
    /// return.
    fn stated_alias(&self, spelling: &str) -> Stated {
        let scope = self.input.scope();
        let id = match stated_holder(self.txn, self.keys, scope, spelling) {
            Ok(StatedHolder::One(id)) => id,
            Ok(StatedHolder::Absent) => return Stated::Absent,
            Ok(StatedHolder::Several) => {
                self.note(IdentityPath::Ambiguous, []);
                return Stated::Ambiguous;
            }
            Err(error) => {
                self.error.set(Some(error.into()));
                return Stated::Ambiguous;
            }
        };
        if self
            .restating
            .as_ref()
            .is_some_and(|bound| !bound.contains(id))
        {
            return Stated::Absent;
        }
        let declared_type = match entity_identity_get_inside_wtxn(self.txn, id) {
            Ok(Some(row)) => {
                let entity_type = row.entity_type();
                (entity_type != OPEN_ASSERTION_ENTITY_TYPE).then_some(entity_type)
            }
            Ok(None) => return Stated::Absent,
            Err(error) => {
                self.error.set(Some(error.into()));
                return Stated::Ambiguous;
            }
        };
        self.note(IdentityPath::Alias, []);
        self.stated.borrow_mut().insert(id, declared_type);
        Stated::Bound((id, declared_type))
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
                self.source_agents.borrow_mut().insert(entity);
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
                match kind_qualified_tag(
                    self.keys,
                    self.generation,
                    OPEN_ASSERTION_ENTITY_TYPE,
                    spelling,
                    kind,
                ) {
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
                        let read = name_tag_of(
                            self.keys,
                            self.generation,
                            OPEN_ASSERTION_ENTITY_TYPE,
                            spelling,
                        )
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
                            (true, Naming::Known),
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
                Naming::Known,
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
        let read = fold_key(self.keys, self.generation, entity_type, folded)?;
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
                            NamedBy::Alias(name_tag_of(
                                self.keys,
                                self.generation,
                                entity_type,
                                spelling,
                            )?),
                        )
                    }
                    TagHolder::Merged { .. } | TagHolder::Deleted => {
                        AssertionEntityResolution::Unresolved(Some(name_tag_of(
                            self.keys,
                            self.generation,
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
    /// A particular description's vacant name of a kind resolves first to the
    /// one entity of its type and kind, staged here or live in the space,
    /// whose name or alias folds alike ([`FoldedName`]): "turtles" binds the
    /// `turtle` thing. Words declared generic ([`Naming::Generic`]) create no
    /// person.
    ///
    /// A new entity exists only where a role of an admitted fact binds it: a
    /// mention ([`Naming::Mention`]) binds the entity the space holds under
    /// its spelling or the one a role of this memory staged, gives neither a
    /// kind nor confirmation, and creates none.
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
                if bound.is_some() && naming.creates_entity() {
                    self.settle_kind(id, kind.as_ref());
                    if sourced || kind.is_some() || entity_type != OPEN_ASSERTION_ENTITY_TYPE {
                        self.confirm_if_open(id);
                    }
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
            // A mention binds only an entity a role of this memory staged; it
            // creates none and adds nothing to the staged creation.
            Ok(AssertionEntityResolution::Vacant { tag, .. }) if !naming.creates_entity() => self
                .names
                .borrow()
                .get(&(entity_type, tag))
                .and_then(|staged| staged.first().map(|&(_, id)| id)),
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
                    // Typed evidence naming an entity this admission staged
                    // open creates it confirmed.
                    if let Some(creation) = self.creations.borrow_mut().get_mut(&id) {
                        creation.opening = None;
                    }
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
                // A spelling a memory stated for one live entity binds it,
                // whatever entity type the mention proposed.
                if naming.binds_individual() && qualified_by.is_none() {
                    match self.stated_alias(spelling) {
                        Stated::Bound((id, _)) => {
                            self.settle_kind(id, kind.as_ref());
                            return Some(id);
                        }
                        Stated::Ambiguous => return None,
                        Stated::Absent => {}
                    }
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
                    Some(_) => match word_keys(self.keys, self.generation, entity_type, spelling) {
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
                        opening: None,
                        group: None,
                        source_agent: false,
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
            generation: txn.tag_generation(scope).map_err(EntityOpError::from)?,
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
            stated: RefCell::default(),
            confirmations: RefCell::default(),
            source_agents: RefCell::default(),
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
        // A source agent this memory creates carries the mark in its
        // creation; an existing one is marked by its first mention.
        {
            let agents = resolver.source_agents.borrow();
            for (id, creation) in resolver.creations.borrow_mut().iter_mut() {
                creation.source_agent |= agents.contains(id);
            }
        }
        let effects = project_assertions(
            &input,
            HoldsPredicate::resolve_for_write(txn)?,
            &candidates,
            &participants,
            StagedEntities::new(
                &resolver.creations.borrow(),
                &resolver.settled.borrow(),
                &resolver.confirmations.borrow(),
                &resolver.source_agents.borrow(),
            ),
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
        let generation = resolver.generation;
        let trace = resolver.trace.into_inner();
        let paths = trace.paths();
        let prepared = prepare_set(rows, effects, ticket, generation)?.with_resolution_trace(trace);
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
