use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionReason, AssertionCandidate, AssertionId,
    AssertionPredicateDef, AssertionRole, CandidateAttribution, CandidateAttributionAgent,
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateHolder, CandidateIdentity,
    CandidatePredicate, CandidateQuantity, CandidateQuantityOf, CandidateRef, CandidateReference,
    CandidateRole, CandidateSlot, CandidateSourceRole, CitationRef, DetectedSpan, DetectionLabelId,
    DowngradeReason, EntityClass, GroupMember, GroupReferent, ProposedTime, ProposedTimeUse,
    ReferentKey, RoleMultiplicity, RoleValueKind, ScalarKind, SlotDowngrade,
};
use brain_core::nodes::entity::AliasEvidence;
use brain_core::nodes::statement::{StatementObject, StatementValue};
use brain_core::nodes::{
    Assertion, AssertionEntityType, AssertionError, AssertionParts, AssertionPredicate,
    AssertionTime, Attribution, AttributionAgent, Circumstance, Citation, CitedValue,
    DeclaredAgent, Fallback, Link, PredicateResolution, Quantity, QuantityOf, QuantityParts,
    QuantityRef, QuantitySpans, QuantityValue, ReferenceLabel, ReferenceResolution, Role,
    RoleIdentity, RoleReference, StructuralSlot, TimeAnchor, Value, ValueError,
};
use brain_core::time::{CivilDateTime, Span};
use brain_core::{EntityId, EntityTypeId, PredicateId};

use crate::assertion_ports::AdmissionInput;
use crate::space_assertion::REFERENT_QUALIFIER;

/// How the identity the composer declared for a role's words binds them.
/// The marking decides whether the words may bind an individual at all,
/// whether they may create a person, and whether a name resolves under the
/// case and number fold.
///
/// - Chat "Leah called" (`named`, known); ticket "it leaks", it → payments-api
///   (`pro_form`, known); chat "I moved" (`speaker`) → `Known`.
/// - Court record "The defendant appealed" (`described`, particular);
///   clinical note "Dr. Patel's nurse" (particular) → `Particular`.
/// - Retail chat "customers love it" (`described`, generic) → `Generic`.
/// - Words with no reference record → `Unlabelled`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Naming {
    /// An individual the space knows, a member of a plural referent, or an
    /// agent of the utterance: matched by its case fold, never stemmed.
    Known,
    /// One particular individual the composer names: matched under the case
    /// and number fold, and created when the space has none.
    Particular,
    /// No individual: the words bind no entity.
    Generic,
    /// Words the composer labels with no reference: they bind an entity the
    /// space knows, or one named with a kind.
    Unlabelled,
    /// Words a fact merely mentions beside its roles (a `referent`
    /// qualifier grounded inside the fact's words, never composed as a
    /// role, whose words are neither a role's cited words nor inside a
    /// holder's words): they bind an entity the space holds or one a role of
    /// the same memory creates, and never create one, so a detected or
    /// listed span no participant binds is no entity.
    Mention,
}

impl Naming {
    /// Whether the words may create an entity of kind person: every marking
    /// but a generic one.
    #[must_use]
    pub const fn creates_person(self) -> bool {
        !matches!(self, Self::Generic)
    }

    /// Whether the name resolves under the case and number fold: a
    /// particular description's, never a known name's.
    #[must_use]
    pub const fn folds_number(self) -> bool {
        matches!(self, Self::Particular)
    }

    /// Whether the words may bind an individual at all.
    #[must_use]
    pub const fn binds_individual(self) -> bool {
        !matches!(self, Self::Generic)
    }

    /// Whether the words may create an entity the space does not hold: a
    /// role's words may, a mention's never.
    #[must_use]
    pub const fn creates_entity(self) -> bool {
        !matches!(self, Self::Mention)
    }

    /// The marking of words carrying `reference`, the composer's record of
    /// their label and declared identity; words with no record are
    /// unlabelled. Words naming an agent of the utterance are known.
    #[must_use]
    pub fn of(reference: Option<&CandidateReference>) -> Self {
        let Some(reference) = reference else {
            return Self::Unlabelled;
        };
        if reference.label.is_deictic() {
            return Self::Known;
        }
        match reference.identity {
            RoleIdentity::Known | RoleIdentity::Members => Self::Known,
            RoleIdentity::Particular => Self::Particular,
            RoleIdentity::Generic => Self::Generic,
        }
    }
}

/// The composer's reference record of the words the role `field` cites at
/// `cited`. A `referent` qualifier is grounded inside a fact's words, never
/// composed, so no composed role's record describes it, even one citing the
/// same words.
fn composed_reference<'c>(
    candidate: &'c AssertionCandidate,
    field: &CandidateRole,
    cited: Option<Span>,
) -> Option<&'c CandidateReference> {
    if matches!(field, CandidateRole::Qualifier { label, .. } if &**label == REFERENT_QUALIFIER) {
        return None;
    }
    candidate.reference_of(field, cited)
}

pub enum EntityEvidence<'a> {
    Finding(&'a DetectedSpan),
    Source {
        role: CandidateSourceRole,
        identity: &'a str,
    },
    /// A referent the composer named, cited at `span`: its spelling is the
    /// composer's `name` for a role's quoted words, otherwise the cited text
    /// of a listed proper name, with the referent label of its kind.
    Named {
        span: Span,
        label: Option<DetectionLabelId>,
        name: Option<&'a str>,
    },
}

pub struct ResolvedEntity {
    pub id: EntityId,
    pub declared_type: Option<EntityTypeId>,
}

/// Entity and predicate lookup use the admitted source's exact space and schema generation.
pub trait AdmissionResolver {
    fn resolve_predicate(&self, surface: &str) -> Option<PredicateId>;

    /// The entity `evidence` names, resolved, or staged as a new one when
    /// its `naming` and kind allow.
    fn resolve_entity(
        &self,
        input: &AdmissionInput<'_>,
        evidence: EntityEvidence<'_>,
        proposed_type: Option<&AssertionEntityType>,
        naming: Naming,
    ) -> Option<ResolvedEntity>;

    /// The live entity of the space, or one this admission already resolved,
    /// whose name or alias is `spelling`. Never creates an entity.
    fn known_entity(&self, spelling: &str) -> Option<ResolvedEntity>;

    /// The entity a referent composition described or kept open under `key`
    /// resolves to: the one entity the space holds under it, else the open
    /// entity staged under it. `None` when nothing may be bound or staged.
    /// `words` are the role's cited words, the display name of an open
    /// entity staged for it. A description key is scoped to `anchor`, the
    /// entity the fact marks as holding the referent ("my boss" → the
    /// speaker); a name identifies on its own and ignores it.
    fn resolve_referent(
        &self,
        key: &ReferentKey,
        words: &str,
        anchor: Option<EntityId>,
    ) -> Option<ResolvedEntity>;

    /// The group `speaker` speaks for, described by `description` (`None`
    /// for "we" or "us" alone): the one the space holds under that speaker
    /// and description, else one staged here whose display name is `words`.
    /// `None` when nothing may be bound or staged.
    fn resolve_group(
        &self,
        speaker: EntityId,
        description: Option<&str>,
        words: &str,
    ) -> Option<ResolvedEntity>;

    /// Whether the entity `id` is itself a group: a speaker's group, or an
    /// entity of the organization kind.
    fn is_group(&self, id: EntityId) -> bool;
}

/// Longest run of words a known name is matched over inside a fact quote.
pub const MAX_KNOWN_NAME_WORDS: usize = 8;

#[derive(Debug)]
pub struct BoundCandidate {
    assertion: Assertion,
    downgrades: Vec<SlotDowngrade>,
    diagnostics: Vec<AdmissionDiagnostic>,
    aliases: Vec<ResolvedAlias>,
    references: Vec<Reference>,
    /// The words each identity claim states as another name, with the
    /// mention text of the entity they name.
    identities: Vec<Reference>,
    holdings: Vec<BoundHolding>,
    dropped_holders: Vec<MissingHolderEvidence>,
    classes: Vec<(EntityId, EntityClass)>,
    descriptions: Vec<BoundDescription>,
    holding: bool,
    /// Roles the fact keeps as their words, holding no key.
    unkeyed_references: u32,
}

/// The description the composer gives an entity filler, scoped to the
/// entity the fact marks as holding it: "my boss Dana" by Velk → Dana is
/// described `boss`, anchored to Velk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundDescription {
    pub entity: EntityId,
    pub words: Box<str>,
    pub anchor: Option<EntityId>,
}

/// The entity a composed holder binds, with the filler it marks and its own
/// words: what scopes the description of the held referent.
#[derive(Clone, Copy, Debug)]
struct Anchor {
    filler: Span,
    quote: Span,
    entity: EntityId,
}

/// What binding a speaker's group adds to the fact beside the group itself:
/// each member's membership, filed as the member holding the group, and the
/// name a group the memory does not cite is mentioned under.
#[derive(Default)]
struct GroupBindings {
    memberships: Vec<BoundHolding>,
    references: Vec<Reference>,
}

impl GroupBindings {
    /// Adds what `other` binds, each membership and each mention span once.
    fn absorb(&mut self, other: Self) {
        for membership in other.memberships {
            if !self
                .memberships
                .iter()
                .any(|known| known.holder == membership.holder && known.held == membership.held)
            {
                self.memberships.push(membership);
            }
        }
        for reference in other.references {
            if !self
                .references
                .iter()
                .any(|known| known.span == reference.span)
            {
                self.references.push(reference);
            }
        }
    }
}

/// A referent the fact's words mark as having one of its fillers: "my
/// ferrets" by Velk → Velk holds the ferrets; "the lessee's deposit" → the
/// lessee holds the deposit. The holder is always a bound entity, never the
/// held referent itself. A member of a speaker's group holds the group: "we
/// won" by Velk → Velk holds the group.
#[derive(Clone, Debug)]
pub struct BoundHolding {
    holder: EntityId,
    citation: Citation,
    held: StatementObject,
}

impl BoundHolding {
    pub const fn holder(&self) -> EntityId {
        self.holder
    }

    /// The evidence naming the holder: the holder's quoted words, or the
    /// memory's creator or audience a deictic word ("my", "your") refers to.
    pub const fn citation(&self) -> Citation {
        self.citation
    }

    /// The held referent: its entity, else the words naming it ("my pets" →
    /// "pets").
    pub const fn held(&self) -> &StatementObject {
        &self.held
    }
}

/// Why a composed holder files no holding. The fact itself is admitted
/// either way, exactly as if no holder had been composed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MissingHolderEvidence {
    /// The holder's words lie outside both the fact's quote and the filler's
    /// words.
    QuoteOutsideFact,
    /// The holder's words are another referent role's words of the fact: a
    /// participant of the fact is no possessor of another ("Omar sold the
    /// boat" marking `Omar` as the boat's holder).
    QuoteOfAnotherRole,
    /// No entity or literal filler of the fact is cited over the holder's
    /// filler.
    NoFiller,
    /// The holder resolves to no entity: a pro-form kept as its words, a
    /// source role the memory does not name, a name with no entity evidence,
    /// or any holder of a derived memory naming no entity its sources bound.
    /// A speaker's group, a described holder and a keyed open holder always
    /// bind an entity in a memory that may create one.
    NothingBound,
    /// The holder is the held referent itself.
    HoldsItself,
    /// The held filler is no entity, and its only words are the holder's.
    UnnamedHeld,
}

/// A role's quoted words that refer to an entity without being its name: a
/// pronoun, relative or demonstrative word, place adverb or descriptive
/// phrase the composer resolved to the referent it named. The entity is
/// mentioned at `span` under `name`; the quoted words become a spelling of
/// the entity only as a stated one ([`AliasEvidence::Stated`]), when the
/// composer labels them a proper name.
#[derive(Clone, Debug)]
struct Reference {
    span: Span,
    name: Box<str>,
}

/// Another spelling of a bound entity the memory's words give it, with the
/// evidence class that gave it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ResolvedAlias {
    entity: EntityId,
    span: Span,
    spelling: Box<str>,
    evidence: AliasEvidence,
}

impl ResolvedAlias {
    pub const fn entity(&self) -> EntityId {
        self.entity
    }
    pub const fn span(&self) -> Span {
        self.span
    }
    pub fn spelling(&self) -> &str {
        &self.spelling
    }
    pub const fn evidence(&self) -> AliasEvidence {
        self.evidence
    }
}

impl BoundCandidate {
    pub const fn assertion(&self) -> &Assertion {
        &self.assertion
    }

    pub fn set_nested(&mut self, nested: bool) {
        self.assertion.set_nested(nested);
    }

    pub fn aliases(&self) -> &[ResolvedAlias] {
        &self.aliases
    }

    /// Roles the fact keeps as their words, holding no key.
    pub const fn unkeyed_references(&self) -> u32 {
        self.unkeyed_references
    }

    /// The spelling an entity mention cited at `span` is recorded under: the
    /// referent's name when the quoted words there only refer to it, `None`
    /// when the quoted words are themselves a name of the entity.
    /// The mention text of the entity an identity claim's words at `span`
    /// name: the words mention it under its own mention, never as a
    /// spelling of their own.
    pub fn identity_name(&self, span: Span) -> Option<&str> {
        self.identities
            .iter()
            .find(|named| named.span == span)
            .map(|named| &*named.name)
    }

    pub fn mention_name(&self, span: Span) -> Option<&str> {
        self.references
            .iter()
            .find(|reference| reference.span == span)
            .map(|reference| &*reference.name)
    }

    /// The holdings the fact's words mark on its fillers.
    pub fn holdings(&self) -> &[BoundHolding] {
        &self.holdings
    }

    /// Why each composed holder that files no holding was dropped.
    pub fn dropped_holders(&self) -> &[MissingHolderEvidence] {
        &self.dropped_holders
    }

    /// The class the composer gives each entity filler ("tournament",
    /// "medication"), at most one per entity.
    pub fn classes(&self) -> &[(EntityId, EntityClass)] {
        &self.classes
    }

    /// The description the composer gives each entity filler beside its
    /// name or as its only identity ("attending physician", "defendant"), at
    /// most one per entity, the first stated, scoped to the entity the fact
    /// marks as holding the filler. Generic words carry none.
    pub fn descriptions(&self) -> &[BoundDescription] {
        &self.descriptions
    }

    /// Whether the fact states that its subject stands in a lasting relation
    /// to its object: a possession, a kinship, a membership or a part.
    pub const fn holding(&self) -> bool {
        self.holding
    }

    pub fn into_parts(self) -> (Assertion, Vec<SlotDowngrade>, Vec<AdmissionDiagnostic>) {
        (self.assertion, self.downgrades, self.diagnostics)
    }
}

pub struct AdmissionBindings<'a> {
    input: &'a AdmissionInput<'a>,
    resolver: &'a dyn AdmissionResolver,
    /// The memory text's words, each folded as a name is.
    cited_words: std::cell::OnceCell<Vec<String>>,
}

struct BoundField<'a> {
    candidate: &'a CandidateRole,
    value: CitedValue,
    entity_type: Option<EntityTypeId>,
}

/// What binding one role produced: the bound field, why it was downgraded,
/// the time diagnostic it raised, what a speaker's group it binds adds to
/// the fact, and whether it was kept as its words for holding no key.
struct FieldBinding<'a> {
    field: BoundField<'a>,
    downgrade: Option<DowngradeReason>,
    diagnostic: Option<AdmissionDiagnosticKind>,
    groups: GroupBindings,
    unkeyed: bool,
}

struct BoundEntity {
    value: CitedValue,
    entity_type: Option<EntityTypeId>,
    downgrade: Option<DowngradeReason>,
    /// What a speaker's group bound here adds to the fact.
    groups: GroupBindings,
}

/// What an entity reference binds outside a role: the entity it names, or
/// the words it cites when it names none.
enum BoundReferent {
    Entity { id: EntityId, citation: Citation },
    Words { text: Box<str>, citation: Citation },
}

struct BoundPredicate<'a> {
    predicate: AssertionPredicate,
    fallback: Fallback,
    roles: Vec<Option<&'a AssertionRole>>,
}

impl<'a> AdmissionBindings<'a> {
    pub fn new(input: &'a AdmissionInput<'a>, resolver: &'a dyn AdmissionResolver) -> Self {
        Self {
            input,
            resolver,
            cited_words: std::cell::OnceCell::new(),
        }
    }

    pub fn bind_candidate(
        &self,
        ordinal: u32,
        candidate: &AssertionCandidate,
    ) -> Result<BoundCandidate, AdmissionReason> {
        let parts = candidate.parts();
        if parts.schema_generation != self.input.schema_generation_id() {
            return Err(AdmissionReason::StaleReference);
        }
        if parts.id != ordinal {
            return Err(AdmissionReason::InvalidAssertion);
        }
        let quote = self.input.citation(parts.span)?;
        let span = quote.span();
        let (anchors, mut groups) = self.holder_anchors(candidate, span);
        let mut unkeyed_references = 0_u32;
        let mut diagnostics = Vec::new();
        let mut downgrades = Vec::new();
        let mut aliases = Vec::new();
        let mut references = Vec::new();
        let mut identities = Vec::new();
        let mut descriptions: Vec<BoundDescription> = Vec::new();
        let mut fields = Vec::with_capacity(candidate.filler_count());
        for (index, field) in candidate.fields().enumerate() {
            let naming = self.role_naming(candidate, field);
            let anchor = field
                .value()
                .citation()
                .and_then(|citation| self.input.citation(citation).ok())
                .and_then(|quote| anchor_of(quote.span(), &anchors));
            let FieldBinding {
                field: mut bound,
                downgrade: reason,
                diagnostic: time_diagnostic,
                groups: field_groups,
                unkeyed,
            } = self.bind_field(field, span, naming, anchor)?;
            groups.absorb(field_groups);
            unkeyed_references = unkeyed_references.saturating_add(u32::from(unkeyed));
            bound.value.reference = self.role_reference(candidate, field, &bound.value)?;
            if let Some(reason) = reason {
                downgrades.push(SlotDowngrade {
                    ordinal,
                    slot: field.slot(),
                    filler: index as u16,
                    reason,
                });
            }
            if let Some(kind) = time_diagnostic {
                if !diagnostics
                    .iter()
                    .any(|row: &AdmissionDiagnostic| row.kind == kind)
                {
                    diagnostics.push(AdmissionDiagnostic {
                        ordinal,
                        kind,
                        path: None,
                    });
                }
            }
            if let (
                CandidateSlot::Entity(entity),
                CitedValue {
                    value: Value::Entity { id, .. },
                    ..
                },
            ) = (field.value(), &bound.value)
            {
                // Words declared generic describe no individual; an entity
                // described while holding itself keeps the description
                // unscoped.
                let generic = self.role_naming(candidate, field) == Naming::Generic;
                if let Some(description) = described_as(entity).filter(|_| !generic) {
                    if !descriptions.iter().any(|known| known.entity == *id) {
                        descriptions.push(BoundDescription {
                            entity: *id,
                            words: description.into(),
                            anchor: anchor.filter(|anchor| anchor != id),
                        });
                    }
                }
            }
            // A described or open referent's mention is recorded under the
            // key's words, never under the role's own words.
            if let (
                CandidateSlot::Entity(entity),
                CitedValue {
                    value: Value::Entity { .. },
                    citation: Citation::Span(span),
                    ..
                },
            ) = (field.value(), &bound.value)
            {
                if let Some(words) = referent_key(&entity.reference).map(|key| key.words()) {
                    if !references
                        .iter()
                        .any(|known: &Reference| known.span == *span)
                    {
                        references.push(Reference {
                            span: *span,
                            name: words.into(),
                        });
                    }
                }
            }
            if let (
                CandidateSlot::Entity(entity),
                CitedValue {
                    value: Value::Entity { id, .. },
                    citation: Citation::Span(span),
                    ..
                },
            ) = (field.value(), &bound.value)
            {
                if let Some(name) = entity.resolved_name() {
                    let surface = span
                        .slice(self.input.text())
                        .map_err(|_| AdmissionReason::InvalidCitation)?;
                    if crate::entity::ops::normalize_name(surface)
                        != crate::entity::ops::normalize_name(name)
                    {
                        match &entity.reference {
                            CandidateEntityRef::Finding(_) if is_name_sized(name) => {
                                aliases.push(ResolvedAlias {
                                    entity: *id,
                                    span: *span,
                                    spelling: name.into(),
                                    evidence: AliasEvidence::Confirmed,
                                });
                            }
                            // A detected name the composer gave the referent's
                            // name is another name of the entity, recorded as
                            // its spelling ("Bobby" for Robert Mensah).
                            CandidateEntityRef::Named(_)
                                if is_name_sized(surface) && self.detects_name_at(*span) => {}
                            // Undetected words the composer labels a proper
                            // name of the referent are a stated spelling of
                            // it; the mention is recorded under the name.
                            CandidateEntityRef::Named(_) => {
                                let stated = self.states_alias(
                                    entity,
                                    composed_reference(candidate, field, Some(*span)),
                                    bound
                                        .value
                                        .reference
                                        .as_ref()
                                        .map(RoleReference::resolution),
                                    surface,
                                    name,
                                );
                                if stated {
                                    aliases.push(ResolvedAlias {
                                        entity: *id,
                                        span: *span,
                                        spelling: surface.into(),
                                        evidence: AliasEvidence::Stated,
                                    });
                                }
                                references.push(Reference {
                                    span: *span,
                                    name: name.into(),
                                });
                            }
                            CandidateEntityRef::Finding(_)
                            | CandidateEntityRef::Source(_)
                            | CandidateEntityRef::Described(_)
                            | CandidateEntityRef::Open(_)
                            | CandidateEntityRef::Group(_) => {}
                        }
                    }
                }
            }
            fields.push(bound);
        }
        let claims = candidate.identities();
        for (index, claim) in claims.iter().enumerate() {
            let stated = claims[..index]
                .iter()
                .find(|known| known.words == claim.words);
            let bound = match stated {
                // Restating a claim adds nothing.
                Some(known) if known.target == claim.target => continue,
                Some(_) => Err(AdmissionDiagnosticKind::SameAsMalformed),
                None => self.bind_identity(claim, &fields, &references, span),
            };
            match bound {
                Ok((alias, named)) => {
                    aliases.push(alias);
                    identities.push(named);
                }
                Err(kind) => diagnostics.push(AdmissionDiagnostic {
                    ordinal,
                    kind,
                    path: Some(claim.path),
                }),
            }
        }
        let (mut holdings, dropped_holders, holder_groups) = self.bind_holdings(
            candidate,
            &fields,
            (span, &anchors),
            &mut references,
            &mut aliases,
        );
        groups.absorb(holder_groups);
        for membership in groups.memberships {
            if !holdings
                .iter()
                .any(|known| known.holder == membership.holder && known.held == membership.held)
            {
                holdings.push(membership);
            }
        }
        for reference in groups.references {
            if !references.iter().any(|known| known.span == reference.span) {
                references.push(reference);
            }
        }
        let classes = classes_of(candidate, &fields);

        let mut roles = Vec::with_capacity(parts.roles.len());
        let mut circumstances = Vec::with_capacity(parts.circumstances.len());
        let (predicate, fallback) = if let Some(predicate) = &parts.predicate {
            let bound =
                self.bind_predicate(ordinal, predicate, candidate, &fields, &mut diagnostics)?;
            for (field, binding) in fields.into_iter().zip(bound.roles) {
                let mut value = field.value;
                value.schema_role = binding.map(|role| role.name.clone());
                put_field(field.candidate, value, &mut roles, &mut circumstances)?;
            }
            (Some(bound.predicate), bound.fallback)
        } else {
            roles.extend(fields.into_iter().filter_map(|field| {
                matches!(field.value.value, Value::Entity { .. })
                    .then_some(Role::About(field.value))
            }));
            roles.push(Role::Content {
                value: cited(Value::Literal(quote.text().into()), Citation::Span(span)),
                question: None,
            });
            (
                None,
                Fallback::Unstructured {
                    created_at: self.input.created_at_for(span).cloned(),
                },
            )
        };

        if relates_a_mention_to_itself(&roles, &circumstances) {
            return Err(AdmissionReason::SelfRelation);
        }
        self.known_referents(span, &mut roles, &circumstances)?;

        let attribution = parts
            .attribution
            .iter()
            .map(|step| self.bind_attribution(step, span))
            .collect::<Result<_, _>>()?;
        let links = parts
            .links
            .iter()
            .map(|link| {
                Ok(Link {
                    kind: link.kind,
                    target: self.reference(link.target)?,
                })
            })
            .collect::<Result<_, _>>()?;
        let assertion = Assertion::new(
            AssertionParts {
                id: parts.id,
                text: parts.text.clone(),
                span,
                kind: parts.kind,
                property: parts.property.clone().filter(|_| predicate.is_some()),
                predicate,
                roles,
                circumstances,
                polarity: parts.polarity,
                modality: parts.modality,
                recurrence: parts.recurrence,
                attribution,
                links,
                nested: parts.nested,
                schema_generation: self.input.schema_generation_id(),
                fallback,
            },
            self.input.text(),
        )
        .map_err(assertion_refusal)?;
        Ok(BoundCandidate {
            assertion,
            downgrades,
            diagnostics,
            aliases,
            references,
            identities,
            holdings,
            dropped_holders,
            classes,
            descriptions,
            holding: candidate.holding(),
            unkeyed_references,
        })
    }

    /// Binds each composed holder to the filler its quote marks and to the
    /// entity it names. A holder that fails any check files no holding and is
    /// reported with its reason; it never fails the fact. Returns as well
    /// what the speaker's groups the holders bind add to the fact.
    fn bind_holdings(
        &self,
        candidate: &AssertionCandidate,
        fields: &[BoundField<'_>],
        (span, anchors): (Span, &[Anchor]),
        references: &mut Vec<Reference>,
        aliases: &mut Vec<ResolvedAlias>,
    ) -> (Vec<BoundHolding>, Vec<MissingHolderEvidence>, GroupBindings) {
        let fillers = held_fillers(fields);
        let mut holdings: Vec<BoundHolding> = Vec::new();
        let mut dropped = Vec::new();
        let mut groups = GroupBindings::default();
        for holder in candidate.holders() {
            let reference = holder_reference(candidate, holder);
            let words = HolderWords {
                naming: Naming::of(reference),
                reference,
                anchor: holder_anchor(holder, anchors),
            };
            let (bound, holder_groups) =
                self.bind_holding(holder, words, fields, &fillers, span, (references, aliases));
            groups.absorb(holder_groups);
            match bound {
                Ok(holding) => {
                    if !holdings
                        .iter()
                        .any(|known| known.holder == holding.holder && known.held == holding.held)
                    {
                        holdings.push(holding);
                    }
                }
                Err(reason) => dropped.push(reason),
            }
        }
        (holdings, dropped, groups)
    }

    /// Binds one composed holder, returning its holding or why it files
    /// none, beside what a speaker's group it binds adds to the fact either
    /// way.
    fn bind_holding(
        &self,
        holder: &CandidateHolder,
        words: HolderWords<'_>,
        fields: &[BoundField<'_>],
        fillers: &[(usize, Span)],
        span: Span,
        (references, aliases): (&mut Vec<Reference>, &mut Vec<ResolvedAlias>),
    ) -> (Result<BoundHolding, MissingHolderEvidence>, GroupBindings) {
        let mut groups = GroupBindings::default();
        let holding = self.bind_holding_to(
            holder,
            words,
            (fields, fillers, span),
            (references, aliases),
            &mut groups,
        );
        (holding, groups)
    }

    fn bind_holding_to(
        &self,
        holder: &CandidateHolder,
        words: HolderWords<'_>,
        (fields, fillers, span): (&[BoundField<'_>], &[(usize, Span)], Span),
        (references, aliases): (&mut Vec<Reference>, &mut Vec<ResolvedAlias>),
        groups: &mut GroupBindings,
    ) -> Result<BoundHolding, MissingHolderEvidence> {
        let naming = words.naming;
        let text = self.input.text();
        let (filler, quote) = (holder.filler(), holder.quote());
        if self.input.citation(CitationRef::Text(quote)).is_err() {
            return Err(MissingHolderEvidence::QuoteOutsideFact);
        }
        let field = &fields[holder_placement(quote, span, filler, fillers, fields)?];
        let entity = holder.holder();
        let mut bound = self
            .bind_entity(
                &entity.reference,
                entity.resolved_name(),
                span,
                entity.proposed_type.as_ref(),
                naming,
                words.anchor,
            )
            .map_err(|_| MissingHolderEvidence::NothingBound)?;
        groups.absorb(std::mem::take(&mut bound.groups));
        let named = match field.candidate.value() {
            CandidateSlot::Entity(entity) => entity.resolved_name(),
            _ => None,
        };
        let (holder_id, held) = holding_of(&bound.value.value, &field.value, named, text, quote)?;
        if let (CandidateEntityRef::Named(_), Some(name), Citation::Span(cited)) = (
            &entity.reference,
            entity.resolved_name(),
            bound.value.citation,
        ) {
            let surface = cited
                .slice(text)
                .map_err(|_| MissingHolderEvidence::NothingBound)?;
            if crate::entity::ops::normalize_name(surface)
                != crate::entity::ops::normalize_name(name)
                && !(is_name_sized(surface) && self.detects_name_at(cited))
                && !references.iter().any(|reference| reference.span == cited)
            {
                if self.states_alias(entity, words.reference, None, surface, name) {
                    aliases.push(ResolvedAlias {
                        entity: holder_id,
                        span: cited,
                        spelling: surface.into(),
                        evidence: AliasEvidence::Stated,
                    });
                }
                references.push(Reference {
                    span: cited,
                    name: name.into(),
                });
            }
        }
        Ok(BoundHolding {
            holder: holder_id,
            citation: bound.value.citation,
            held,
        })
    }

    /// Adds a `referent` qualifier for each known entity named inside the
    /// fact's evidence that no other filler of the fact already links: the
    /// longest known name wins at each word, and names never overlap.
    fn known_referents(
        &self,
        evidence: Span,
        roles: &mut Vec<Role>,
        circumstances: &[Circumstance],
    ) -> Result<(), AdmissionReason> {
        let text = self.input.text();
        let quote = evidence
            .slice(text)
            .map_err(|_| AdmissionReason::InvalidCitation)?;
        let mut linked = Vec::new();
        for filler in roles
            .iter()
            .map(Role::filler)
            .chain(circumstances.iter().map(Circumstance::filler))
        {
            if let Value::Entity { id, .. } = &filler.value {
                let cited = match filler.citation {
                    Citation::Span(span) => Some(span),
                    _ => None,
                };
                linked.push((*id, cited));
            }
        }
        let words = word_spans(quote);
        let mut next = 0;
        while next < words.len() {
            let first = words[next];
            let longest = (next..words.len().min(next + MAX_KNOWN_NAME_WORDS))
                .rev()
                .find_map(|last| {
                    let spelling = &quote[first.0..words[last].1];
                    self.resolver
                        .known_entity(spelling)
                        .map(|known| (last, spelling, known))
                });
            let Some((last, spelling, known)) = longest else {
                next += 1;
                continue;
            };
            next = last + 1;
            let offset = |byte: usize| {
                u32::try_from(byte)
                    .ok()
                    .and_then(|byte| evidence.start().checked_add(byte))
                    .ok_or(AdmissionReason::InvalidCitation)
            };
            let span = Span::new(offset(first.0)?, offset(words[last].1)?)
                .map_err(|_| AdmissionReason::InvalidCitation)?;
            let overlaps = |other: Option<Span>| {
                other.is_some_and(|other| other.start() < span.end() && span.start() < other.end())
            };
            if linked
                .iter()
                .any(|&(id, other)| id == known.id || overlaps(other))
            {
                continue;
            }
            linked.push((known.id, Some(span)));
            roles.push(Role::Qualifier {
                label: REFERENT_QUALIFIER.into(),
                value: cited(
                    Value::Entity {
                        id: known.id,
                        text: Some(spelling.into()),
                        open_type: None,
                    },
                    Citation::Span(span),
                ),
            });
        }
        Ok(())
    }

    fn bind_predicate(
        &self,
        ordinal: u32,
        candidate: &CandidatePredicate,
        assertion: &AssertionCandidate,
        fields: &[BoundField<'_>],
        diagnostics: &mut Vec<AdmissionDiagnostic>,
    ) -> Result<BoundPredicate<'_>, AdmissionReason> {
        let quote = candidate
            .citation
            .map(|citation| self.input.citation(citation))
            .transpose()?;
        let sense = &candidate.sense;
        if sense.span() != quote.map(|quote| quote.span())
            || sense.text() != quote.map(|quote| quote.text())
        {
            return Err(AdmissionReason::InvalidCitation);
        }

        let schema = self.input.schema();
        let alias = quote
            .and_then(|quote| self.resolver.resolve_predicate(quote.text()))
            .or_else(|| self.resolver.resolve_predicate(sense.base_form()))
            .and_then(|id| schema.predicate(id));
        let definition = || {
            let mut definitions = schema
                .predicates()
                .iter()
                .filter(|definition| definition.description.as_deref() == Some(sense.definition()));
            let matched = definitions.next()?;
            (definitions.next().is_none() && Some(matched) != alias).then_some(matched)
        };
        let mut mismatch = None;
        let mut declared = None;
        let mut bindings = Vec::new();
        for definition in alias
            .into_iter()
            .chain(std::iter::once_with(definition).flatten())
        {
            match match_roles(definition, assertion, fields) {
                Ok(matched) => {
                    declared = Some(definition.id);
                    bindings = matched;
                    break;
                }
                Err(kind) => mismatch = Some(kind),
            }
        }
        let (resolution, fallback) = match declared {
            Some(id) => (PredicateResolution::Declared(id), Fallback::Declared),
            None => {
                if let Some(kind) = mismatch {
                    diagnostics.push(AdmissionDiagnostic {
                        ordinal,
                        kind,
                        path: None,
                    });
                }
                bindings.resize(fields.len(), None);
                (PredicateResolution::Open, Fallback::Open)
            }
        };
        let predicate = AssertionPredicate::new(
            sense.base_form().into(),
            sense.definition().into(),
            sense.text().map(Into::into),
            sense.span(),
            sense.lang().into(),
            resolution,
            self.input.text(),
        )
        .map_err(value_refusal)?
        .with_symmetric(sense.is_symmetric());
        Ok(BoundPredicate {
            predicate,
            fallback,
            roles: bindings,
        })
    }

    /// The stated spelling an identity claim gives the entity its target
    /// filler bound ([`AliasEvidence::Stated`]): the claim's quoted words,
    /// recorded under the single-holder and review rules of stated
    /// spellings whatever the fact's predicate says. The words mention the
    /// entity under the target's own mention text, so they confirm no
    /// spelling of it.
    ///
    /// - Ward note "the charge nurse, known on the floor as Sunny", the
    ///   nurse bound to an entity → `Sunny` is its stated spelling.
    /// - Lab note "the reading, logged as R-4", the reading kept as a value
    ///   → [`AdmissionDiagnosticKind::SameAsNoEntity`].
    ///
    /// # Errors
    ///
    /// [`AdmissionDiagnosticKind::SameAsMalformed`] for words an earlier
    /// claim of the fact gives another target (checked by the caller), words
    /// that cite nothing or are no name in length, a target several fillers cite, or a
    /// target filler citing the claim's own words;
    /// [`AdmissionDiagnosticKind::SameAsNoEntity`] for a target no filler
    /// holds or one that bound no cited entity.
    fn bind_identity(
        &self,
        claim: &CandidateIdentity,
        fields: &[BoundField<'_>],
        references: &[Reference],
        span: Span,
    ) -> Result<(ResolvedAlias, Reference), AdmissionDiagnosticKind> {
        let quote = self
            .input
            .citation(CitationRef::Text(claim.words))
            .map_err(|_| AdmissionDiagnosticKind::SameAsMalformed)?;
        if !is_name_sized(quote.text()) {
            return Err(AdmissionDiagnosticKind::SameAsMalformed);
        }
        let mut targets = fields
            .iter()
            .filter(|field| field.candidate.value().identity_target() == Some(claim.target));
        let target = match (targets.next(), targets.next()) {
            (Some(target), None) => target,
            (None, _) => return Err(AdmissionDiagnosticKind::SameAsNoEntity),
            (Some(_), Some(_)) => return Err(AdmissionDiagnosticKind::SameAsMalformed),
        };
        // Words naming the filler that cites those very words name nothing new.
        if target.value.citation == Citation::Span(quote.span()) {
            return Err(AdmissionDiagnosticKind::SameAsMalformed);
        }
        let entity = match &target.value.value {
            Value::Entity { id, .. } => *id,
            Value::Literal(_) | Value::Quantity(_) | Value::Time(_) | Value::Assertion(_) => {
                return Err(AdmissionDiagnosticKind::SameAsNoEntity)
            }
        };
        let name: Box<str> = match target.value.citation {
            Citation::Span(cited) => match references.iter().find(|known| known.span == cited) {
                Some(known) => known.name.clone(),
                None => cited
                    .slice(self.input.text())
                    .map_err(|_| AdmissionDiagnosticKind::SameAsNoEntity)?
                    .into(),
            },
            Citation::Creator => self
                .input
                .source_identity(CandidateSourceRole::Creator, span)
                .ok_or(AdmissionDiagnosticKind::SameAsNoEntity)?
                .into(),
            Citation::PrimaryAudience => self
                .input
                .source_identity(CandidateSourceRole::Audience, span)
                .ok_or(AdmissionDiagnosticKind::SameAsNoEntity)?
                .into(),
            Citation::Inferred => return Err(AdmissionDiagnosticKind::SameAsNoEntity),
        };
        Ok((
            ResolvedAlias {
                entity,
                span: quote.span(),
                spelling: quote.text().into(),
                evidence: AliasEvidence::Stated,
            },
            Reference {
                span: quote.span(),
                name,
            },
        ))
    }

    /// Whether the words at `span` are a participant's words in the fact: the
    /// very words a role or circumstance cites, or words inside a composed
    /// holder's words ("Velk" of "Velk's"). A mention of such words names
    /// that participant's referent.
    fn names_a_participant(&self, candidate: &AssertionCandidate, span: Span) -> bool {
        candidate.fields().any(|field| {
            !is_mention(field)
                && field
                    .value()
                    .citation()
                    .and_then(|citation| self.input.citation(citation).ok())
                    .is_some_and(|quote| quote.span() == span)
        }) || candidate
            .holders()
            .any(|holder| within(span, holder.quote()))
    }

    /// How the composer marks the words of the role `field`: the identity
    /// its reference record declares.
    fn role_naming(&self, candidate: &AssertionCandidate, field: &CandidateRole) -> Naming {
        let span = field
            .value()
            .citation()
            .and_then(|citation| self.input.citation(citation).ok())
            .map(|quote| quote.span());
        if is_mention(field) && !span.is_some_and(|span| self.names_a_participant(candidate, span))
        {
            return Naming::Mention;
        }
        // Words an identity claim states as another name of a filler are no
        // referent of their own.
        if span.is_some_and(|span| {
            candidate
                .identities()
                .iter()
                .any(|claim| claim.words == span)
        }) {
            return Naming::Generic;
        }
        Naming::of(composed_reference(candidate, field, span))
    }

    /// Whether `surface`, words the composer resolved to the referent it
    /// names `name` and that no detector finds as a name, state another
    /// spelling of the entity ([`AliasEvidence::Stated`]): the composer labels
    /// them a proper name (never a pro-form, description or deictic word) of
    /// one individual, its own resolution bound them (no identity rule), they
    /// are name-sized, and the referent is one the space knows or one this
    /// memory also cites by its name.
    ///
    /// - Retail chat "our supplier Lindgren Textiles, LT for short", LT →
    ///   Lindgren Textiles → stated.
    /// - Clinical note "she was discharged", she → Ana Ruiz (`pro_form`) → not.
    /// - Ops ticket "a technician rebooted it" (`described`, generic) → not.
    fn states_alias(
        &self,
        entity: &CandidateEntity,
        reference: Option<&CandidateReference>,
        resolution: Option<ReferenceResolution>,
        surface: &str,
        name: &str,
    ) -> bool {
        let Some(reference) = reference else {
            return false;
        };
        reference.label == ReferenceLabel::Named
            && entity.identity_rule().is_none()
            && resolution
                .is_none_or(|resolution| matches!(resolution, ReferenceResolution::Composer))
            && is_name_sized(surface)
            && match reference.identity {
                RoleIdentity::Known => true,
                RoleIdentity::Particular => self.cites_name(name),
                RoleIdentity::Members | RoleIdentity::Generic => false,
            }
    }

    /// Whether the memory text cites every word of `name`, in order and
    /// adjacent, each compared under the name fold.
    fn cites_name(&self, name: &str) -> bool {
        let named = folded_words(name);
        if named.is_empty() {
            return false;
        }
        let cited = self
            .cited_words
            .get_or_init(|| folded_words(self.input.text()));
        cited
            .windows(named.len())
            .any(|run| run == named.as_slice())
    }

    /// The reference record of the role `field` bound as `value`: the
    /// composer's label for its words, resolved by the declared agent the
    /// role binds, by the identity rule that bound its words to an entity,
    /// by the composer when it binds any other entity, and unresolved when
    /// its words stay a literal. Words an identity rule bound carry a record
    /// even when the composer labelled none (a `named` record of the cited
    /// words), so the binding can be split off again.
    fn role_reference(
        &self,
        candidate: &AssertionCandidate,
        field: &CandidateRole,
        value: &CitedValue,
    ) -> Result<Option<RoleReference>, AdmissionReason> {
        let cited = field
            .value()
            .citation()
            .and_then(|citation| self.input.citation(citation).ok())
            .map(|quote| quote.span());
        // A referent kept open without a key is kept as its words, resolved
        // by no one: it carries no reference record.
        if let CandidateSlot::Entity(CandidateEntity {
            reference: CandidateEntityRef::Open(open),
            ..
        }) = field.value()
        {
            if open.key().is_none() {
                return Ok(None);
            }
        }
        let (span, label, declared) = match composed_reference(candidate, field, cited) {
            // Words declared to name an individual that bound none are never
            // stored: the fact is refused.
            Some(reference)
                if reference.identity != RoleIdentity::Generic
                    && !matches!(value.value, Value::Entity { .. }) =>
            {
                return Err(AdmissionReason::InvalidReference);
            }
            Some(reference) => (reference.span, reference.label, reference.agent),
            None if identity_rule(field.value()).is_some()
                && matches!(value.value, Value::Entity { .. }) =>
            {
                (cited, ReferenceLabel::Named, None)
            }
            None => return Ok(None),
        };
        let resolution = reference_resolution(label, declared, field.value(), &value.value);
        RoleReference::new(span, label, resolution)
            .map(Some)
            .map_err(value_refusal)
    }

    fn bind_field<'b>(
        &self,
        field: &'b CandidateRole,
        span: Span,
        naming: Naming,
        anchor: Option<EntityId>,
    ) -> Result<FieldBinding<'b>, AdmissionReason> {
        let mut entity_type = None;
        let mut downgrade = None;
        let mut diagnostic = None;
        let mut groups = GroupBindings::default();
        let mut unkeyed = false;
        let value = match field.value() {
            CandidateSlot::Entity(reference) => {
                // A role without a key is kept as its words and never
                // becomes an entity.
                unkeyed = matches!(
                    &reference.reference,
                    CandidateEntityRef::Open(open) if open.key().is_none()
                );
                let bound = self.bind_entity(
                    &reference.reference,
                    reference.resolved_name(),
                    span,
                    reference.proposed_type.as_ref(),
                    naming,
                    anchor,
                )?;
                entity_type = bound.entity_type;
                downgrade = bound.downgrade;
                groups = bound.groups;
                bound.value
            }
            CandidateSlot::Literal { text, citation } => {
                let text = match citation {
                    CandidateCitation::ResolvedQuote(quote) => {
                        self.input.citation(*quote)?.text().into()
                    }
                    _ => text.clone(),
                };
                let citation = self.bind_citation(*citation, span)?;
                match (citation, names_entity(field) && naming.binds_individual()) {
                    (Citation::Span(cited_span), true) => {
                        let surface = cited_span
                            .slice(self.input.text())
                            .map_err(|_| AdmissionReason::InvalidCitation)?;
                        match self.resolver.known_entity(surface) {
                            Some(known) => {
                                entity_type = known.declared_type;
                                cited(
                                    Value::Entity {
                                        id: known.id,
                                        text: Some(surface.into()),
                                        open_type: None,
                                    },
                                    citation,
                                )
                            }
                            None => cited(Value::Literal(text), citation),
                        }
                    }
                    _ => cited(Value::Literal(text), citation),
                }
            }
            CandidateSlot::Quantity { value, citation } => cited(
                Value::Quantity(Box::new(self.bind_quantity(value, span)?)),
                self.bind_citation(*citation, span)?,
            ),
            CandidateSlot::Assertion { target, citation } => cited(
                Value::Assertion(self.reference(*target)?),
                self.bind_citation(*citation, span)?,
            ),
            CandidateSlot::Time(time) => {
                // A fact's time is the time it states; a fact stating none
                // keeps its time unknown.
                let (value, issue) = self.bind_time(time, span)?;
                diagnostic = issue;
                let citation = value.span().map_or(Citation::Inferred, Citation::Span);
                cited(Value::Time(Box::new(value)), citation)
            }
        };
        value
            .validate_for_text(self.input.text())
            .map_err(value_refusal)?;
        Ok(FieldBinding {
            field: BoundField {
                candidate: field,
                value,
                entity_type,
            },
            downgrade,
            diagnostic,
            groups,
            unkeyed,
        })
    }

    /// Binds the entity `reference` cites. A described or keyed open
    /// referent's description is scoped to `anchor`, the entity the fact
    /// marks as holding it.
    fn bind_entity(
        &self,
        reference: &CandidateEntityRef,
        name: Option<&str>,
        span: Span,
        proposed_type: Option<&AssertionEntityType>,
        naming: Naming,
        anchor: Option<EntityId>,
    ) -> Result<BoundEntity, AdmissionReason> {
        let (evidence, spelling, citation, mention) = match reference {
            CandidateEntityRef::Finding(id) => {
                let quote = self.input.citation(CitationRef::Finding(*id))?;
                let citation = Citation::Span(quote.span());
                let Some(finding) = self.input.entity_finding(quote) else {
                    if let Some(known) = self.known_named(quote.text(), name, citation) {
                        return Ok(known);
                    }
                    return Ok(BoundEntity {
                        value: cited(Value::Literal(quote.text().into()), citation),
                        entity_type: None,
                        downgrade: Some(DowngradeReason::MissingEntityEvidence),
                        groups: GroupBindings::default(),
                    });
                };
                (
                    EntityEvidence::Finding(finding),
                    quote.text(),
                    citation,
                    Some(quote.text()),
                )
            }
            CandidateEntityRef::Source(role) => {
                let role = *role;
                let identity = self
                    .input
                    .source_identity(role, span)
                    .ok_or(AdmissionReason::InvalidReference)?;
                let citation = source_citation(role, span)?;
                (
                    EntityEvidence::Source { role, identity },
                    identity,
                    citation,
                    None,
                )
            }
            CandidateEntityRef::Named(named) => {
                let quote = self.input.citation(CitationRef::Text(named.span))?;
                // A name with no referent kind, no proposed type and no
                // detection is no evidence of an entity: it binds only an
                // entity the space already knows, else stays the cited words.
                if named.label.is_none()
                    && proposed_type.is_none()
                    && !self.detects_name_at(quote.span())
                {
                    let citation = Citation::Span(quote.span());
                    if let Some(known) = self.known_named(quote.text(), name, citation) {
                        return Ok(known);
                    }
                    return Ok(BoundEntity {
                        value: cited(Value::Literal(quote.text().into()), citation),
                        entity_type: None,
                        downgrade: Some(DowngradeReason::MissingEntityEvidence),
                        groups: GroupBindings::default(),
                    });
                }
                (
                    EntityEvidence::Named {
                        span: quote.span(),
                        label: named.label,
                        name,
                    },
                    name.unwrap_or(quote.text()),
                    Citation::Span(quote.span()),
                    Some(quote.text()),
                )
            }
            CandidateEntityRef::Described(described) => {
                let quote = self.input.citation(CitationRef::Text(described.span()))?;
                let key = ReferentKey::Description(described.description().into());
                return Ok(self.bind_referent(
                    &key,
                    quote.text(),
                    quote.text(),
                    Citation::Span(quote.span()),
                    naming,
                    anchor,
                ));
            }
            CandidateEntityRef::Open(open) => {
                let (words, citation) = match open.span() {
                    Some(cited) => {
                        let quote = self.input.citation(CitationRef::Text(cited))?;
                        (quote.text(), Citation::Span(quote.span()))
                    }
                    None => (open.words(), Citation::Inferred),
                };
                return Ok(match open.key() {
                    // A keyed role the memory does not cite is mentioned at
                    // the fact's own words. Pro-form words name nothing: an
                    // open entity staged for them is displayed by the words
                    // of its key, the antecedent's name or description.
                    Some(key) => {
                        let citation = match citation {
                            Citation::Inferred => Citation::Span(span),
                            cited => cited,
                        };
                        let display = match (open.label(), key) {
                            (ReferenceLabel::ProForm, ReferentKey::Name { name, .. }) => name,
                            (ReferenceLabel::ProForm, ReferentKey::Description(description)) => {
                                description
                            }
                            (
                                ReferenceLabel::Named
                                | ReferenceLabel::Described
                                | ReferenceLabel::Speaker
                                | ReferenceLabel::Addressee
                                | ReferenceLabel::Reader
                                | ReferenceLabel::SpeakerGroup
                                | ReferenceLabel::Narrator,
                                _,
                            ) => words,
                        };
                        self.bind_referent(key, words, display, citation, naming, anchor)
                    }
                    // A role without a key is kept as its words and never
                    // becomes an entity.
                    None => BoundEntity {
                        value: cited(Value::Literal(words.into()), citation),
                        entity_type: None,
                        downgrade: None,
                        groups: GroupBindings::default(),
                    },
                });
            }
            CandidateEntityRef::Group(group) => return self.bind_group(group, span),
        };
        if let Some(entity) =
            self.resolver
                .resolve_entity(self.input, evidence, proposed_type, naming)
        {
            let open_type = entity
                .declared_type
                .is_none()
                .then(|| {
                    proposed_type
                        .filter(|kind| {
                            kind.resolution() == brain_core::nodes::EntityTypeResolution::Open
                        })
                        .map(|kind| Box::new(kind.clone()))
                })
                .flatten();
            return Ok(BoundEntity {
                value: cited(
                    Value::Entity {
                        id: entity.id,
                        text: mention.map(Into::into),
                        open_type,
                    },
                    citation,
                ),
                entity_type: entity.declared_type,
                downgrade: None,
                groups: GroupBindings::default(),
            });
        }
        if let (Some(surface), Citation::Span(_)) = (mention, citation) {
            if let Some(known) = self.known_named(surface, name, citation) {
                return Ok(known);
            }
        }
        Ok(BoundEntity {
            value: cited(Value::Literal(spelling.into()), citation),
            entity_type: None,
            downgrade: naming
                .creates_entity()
                .then_some(DowngradeReason::UnresolvedEntity),
            groups: GroupBindings::default(),
        })
    }

    /// Binds a referent composition described or kept open under `key`,
    /// cited as `words` at `citation`: to the entity the resolver resolves
    /// the key to, an open one it stages displayed by `display`, else to the
    /// words themselves. Words declared generic name no individual: they
    /// stay words and resolve no key.
    fn bind_referent(
        &self,
        key: &ReferentKey,
        words: &str,
        display: &str,
        citation: Citation,
        naming: Naming,
        anchor: Option<EntityId>,
    ) -> BoundEntity {
        let resolved = (naming.binds_individual() && naming.creates_entity())
            .then(|| self.resolver.resolve_referent(key, display, anchor))
            .flatten();
        match resolved {
            Some(entity) => BoundEntity {
                value: cited(
                    Value::Entity {
                        id: entity.id,
                        text: Some(words.into()),
                        open_type: None,
                    },
                    citation,
                ),
                entity_type: entity.declared_type,
                downgrade: None,
                groups: GroupBindings::default(),
            },
            None => BoundEntity {
                value: cited(Value::Literal(words.into()), citation),
                entity_type: None,
                downgrade: (naming.binds_individual() && naming.creates_entity())
                    .then_some(DowngradeReason::UnresolvedEntity),
                groups: GroupBindings::default(),
            },
        }
    }

    /// The entities the fact's composed holders bind, each with the filler
    /// it marks and its own words: what scopes the description of a held
    /// referent. Holders named by their own words bind first; a described
    /// or open holder binds after them, scoped by the holder that holds it
    /// in turn ("my boss's car" → the boss is scoped to the speaker). A
    /// holder whose words lie outside the fact scopes nothing.
    fn holder_anchors(
        &self,
        candidate: &AssertionCandidate,
        span: Span,
    ) -> (Vec<Anchor>, GroupBindings) {
        let mut anchors: Vec<Anchor> = Vec::new();
        let mut groups = GroupBindings::default();
        for described_pass in [false, true] {
            for holder in candidate.holders() {
                let entity = holder.holder();
                let described = matches!(
                    entity.reference,
                    CandidateEntityRef::Described(_) | CandidateEntityRef::Open(_)
                );
                if described != described_pass
                    || self
                        .input
                        .citation(CitationRef::Text(holder.quote()))
                        .is_err()
                    || !(within(holder.quote(), span) || within(holder.quote(), holder.filler()))
                {
                    continue;
                }
                let anchor = holder_anchor(holder, &anchors);
                let naming = Naming::of(holder_reference(candidate, holder));
                // A holder that binds no entity scopes nothing; binding it
                // again for its holding reports why.
                let Ok(bound) = self.bind_entity(
                    &entity.reference,
                    entity.resolved_name(),
                    span,
                    entity.proposed_type.as_ref(),
                    naming,
                    anchor,
                ) else {
                    continue;
                };
                groups.absorb(bound.groups);
                if let Value::Entity { id, .. } = bound.value.value {
                    anchors.push(Anchor {
                        filler: holder.filler(),
                        quote: holder.quote(),
                        entity: id,
                    });
                }
            }
        }
        (anchors, groups)
    }

    /// Binds a speaker's group ("we", "our team"): the offered entity a
    /// member names when that entity is itself a group, else the group the
    /// speaker (the memory's or the segment's creator) speaks for under the
    /// group's description. Each
    /// member holds the group: the speaker always, and each other member
    /// that binds an entity. A group whose speaker the memory does not name
    /// stays its words.
    ///
    /// - Chat by Velk "we won the final" → Velk's undescribed group; Velk
    ///   holds it.
    /// - Clinical note by Dr. Osei "our ward is full" → Dr. Osei's group
    ///   described `ward`.
    /// - Ops chat by Ana "we at Northwind shipped", Northwind offered as an
    ///   organization → Northwind itself; Ana holds it.
    fn bind_group(
        &self,
        group: &GroupReferent,
        span: Span,
    ) -> Result<BoundEntity, AdmissionReason> {
        let (citation, quoted) = match group.span() {
            Some(cited) => {
                let quote = self.input.citation(CitationRef::Text(cited))?;
                (Citation::Span(quote.span()), Some(quote.text()))
            }
            None => (Citation::Span(span), None),
        };
        let description = group.description();
        // The words citing the group, else, for a group only the verb
        // implies, the fact's words. The group is displayed by its
        // description, else by those words.
        let cited_words = match quoted {
            Some(words) => words,
            None => span
                .slice(self.input.text())
                .map_err(|_| AdmissionReason::InvalidCitation)?,
        };
        let words = description.unwrap_or(cited_words);
        let unbound = || BoundEntity {
            value: cited(Value::Literal(words.into()), citation),
            entity_type: None,
            downgrade: Some(DowngradeReason::UnresolvedEntity),
            groups: GroupBindings::default(),
        };
        let speaker_role = group.speaker();
        let creator = CandidateEntityRef::Source(speaker_role);
        let agent_type = source_agent_type();
        // A memory whose speaker its source does not name has no speaker to
        // place the group under.
        let speaker = match self.bind_entity(
            &creator,
            None,
            span,
            agent_type.as_ref(),
            Naming::Known,
            None,
        ) {
            Ok(BoundEntity {
                value:
                    CitedValue {
                        value: Value::Entity { id, .. },
                        ..
                    },
                ..
            }) => id,
            Ok(_) | Err(_) => return Ok(unbound()),
        };
        let offered = group.members().iter().find_map(|member| match member {
            GroupMember::Known(name) => self
                .resolver
                .known_entity(name)
                .filter(|known| self.resolver.is_group(known.id))
                .map(|known| (known, &**name)),
            GroupMember::Speaker | GroupMember::Agent(_) | GroupMember::Named(_) => None,
        });
        let (bound, mention) = match offered {
            Some((known, name)) => (known, Some(name)),
            None => match self.resolver.resolve_group(speaker, description, words) {
                Some(bound) => (bound, None),
                None => return Ok(unbound()),
            },
        };
        let speaker_citation = member_citation(speaker_role, span);
        let mut members = vec![(speaker, speaker_citation)];
        for member in group.members() {
            let member = match member {
                GroupMember::Speaker => Some((speaker, speaker_citation)),
                GroupMember::Agent(role) => {
                    let agent = CandidateEntityRef::Source(*role);
                    // A source agent the memory's source does not name is no
                    // member the group can record.
                    match self.bind_entity(
                        &agent,
                        None,
                        span,
                        agent_type.as_ref(),
                        Naming::Known,
                        None,
                    ) {
                        Ok(BoundEntity {
                            value:
                                CitedValue {
                                    value: Value::Entity { id, .. },
                                    ..
                                },
                            ..
                        }) => Some((id, member_citation(*role, span))),
                        Ok(_) | Err(_) => None,
                    }
                }
                GroupMember::Known(name) | GroupMember::Named(name) => self
                    .resolver
                    .known_entity(name)
                    .map(|known| (known.id, Citation::Inferred)),
            };
            if let Some((id, citation)) = member {
                if id != bound.id && !members.iter().any(|(known, _)| *known == id) {
                    members.push((id, citation));
                }
            }
        }
        let mut groups = GroupBindings::default();
        for (member, citation) in members {
            let holding = BoundHolding {
                holder: member,
                citation,
                held: StatementObject::Entity(bound.id),
            };
            if !groups
                .memberships
                .iter()
                .any(|known| known.holder == holding.holder && known.held == holding.held)
            {
                groups.memberships.push(holding);
            }
        }
        // An offered group is mentioned under its own name, and a speaker's
        // group under the words it is displayed by.
        if let Citation::Span(at) = citation {
            if !groups.references.iter().any(|known| known.span == at) {
                groups.references.push(Reference {
                    span: at,
                    name: mention.unwrap_or(words).into(),
                });
            }
        }
        Ok(BoundEntity {
            value: cited(
                Value::Entity {
                    id: bound.id,
                    text: Some(cited_words.into()),
                    open_type: None,
                },
                citation,
            ),
            entity_type: bound.declared_type,
            downgrade: None,
            groups,
        })
    }

    /// Whether a detector finding of an entity label spans exactly `span`.
    fn detects_name_at(&self, span: Span) -> bool {
        let labels = self.input.schema().detection_labels();
        self.input.findings().as_slice().iter().any(|finding| {
            finding.span == span
                && labels.kind(finding.label)
                    == Some(brain_core::nodes::assertion_derivation::LabelGroupKind::Entity)
        })
    }

    /// The entity the space already knows by the cited `surface`, or by the
    /// composer's `name` for it, whatever the evidence that proposed it.
    fn known_named(
        &self,
        surface: &str,
        name: Option<&str>,
        citation: Citation,
    ) -> Option<BoundEntity> {
        let known = self
            .resolver
            .known_entity(surface)
            .or_else(|| name.and_then(|name| self.resolver.known_entity(name)))?;
        Some(BoundEntity {
            value: cited(
                Value::Entity {
                    id: known.id,
                    text: Some(surface.into()),
                    open_type: None,
                },
                citation,
            ),
            entity_type: known.declared_type,
            downgrade: None,
            groups: GroupBindings::default(),
        })
    }

    /// Binds an entity reference wherever a referent is accepted outside a
    /// role (an attribution agent, what an amount is of): every kind of
    /// reference composition produces binds the entity it names, or stays
    /// the words it cites when it names none.
    fn bind_any_reference(
        &self,
        reference: &CandidateEntityRef,
        span: Span,
    ) -> Result<BoundReferent, AdmissionReason> {
        let bound = self
            .bind_entity(reference, None, span, None, Naming::Unlabelled, None)?
            .value;
        match bound.value {
            Value::Entity { id, .. } => Ok(BoundReferent::Entity {
                id,
                citation: bound.citation,
            }),
            Value::Literal(text) => Ok(BoundReferent::Words {
                text,
                citation: bound.citation,
            }),
            // Binding an entity reference yields an entity or its words,
            // never a value of another type.
            Value::Quantity(_) | Value::Time(_) | Value::Assertion(_) => {
                Err(AdmissionReason::IncompatibleValue)
            }
        }
    }

    fn bind_citation(
        &self,
        citation: CandidateCitation,
        span: Span,
    ) -> Result<Citation, AdmissionReason> {
        match citation {
            CandidateCitation::Quote(quote) | CandidateCitation::ResolvedQuote(quote) => {
                Ok(Citation::Span(self.input.citation(quote)?.span()))
            }
            CandidateCitation::Source(role) => {
                self.input
                    .source_identity(role, span)
                    .ok_or(AdmissionReason::InvalidReference)?;
                source_citation(role, span)
            }
            CandidateCitation::Inferred => Ok(Citation::Inferred),
        }
    }

    fn bind_attribution(
        &self,
        step: &CandidateAttribution,
        span: Span,
    ) -> Result<Attribution, AdmissionReason> {
        let citation = step
            .span
            .map(|citation| self.input.citation(citation))
            .transpose()?;
        let agent_span = citation.map_or(span, |quote| quote.span());
        let agent = match &step.agent {
            CandidateAttributionAgent::Entity(reference) => {
                match self.bind_any_reference(reference, agent_span)? {
                    BoundReferent::Entity { id, .. } => AttributionAgent::Entity(id),
                    BoundReferent::Words { text, .. } => AttributionAgent::Literal(text),
                }
            }
            CandidateAttributionAgent::Literal(text) => AttributionAgent::Literal(text.clone()),
            CandidateAttributionAgent::Source(role) => {
                // The memory's creator states a fact whether or not the source
                // context names the creator; every other source agent must be
                // named there.
                if *role != CandidateSourceRole::Creator {
                    self.input
                        .source_identity(*role, agent_span)
                        .ok_or(AdmissionReason::InvalidReference)?;
                }
                match role {
                    CandidateSourceRole::Creator => AttributionAgent::Creator,
                    CandidateSourceRole::Audience => AttributionAgent::Audience,
                    CandidateSourceRole::Source => AttributionAgent::Source,
                    CandidateSourceRole::SegmentCreator => AttributionAgent::SegmentCreator,
                    // A source agent with no attribution of its own is the
                    // entity the source names.
                    CandidateSourceRole::Organization | CandidateSourceRole::AudienceGroup => {
                        match self
                            .bind_any_reference(&CandidateEntityRef::Source(*role), agent_span)?
                        {
                            BoundReferent::Entity { id, .. } => AttributionAgent::Entity(id),
                            BoundReferent::Words { text, .. } => AttributionAgent::Literal(text),
                        }
                    }
                }
            }
        };
        let evidence = match &step.agent {
            CandidateAttributionAgent::Entity(CandidateEntityRef::Finding(id))
                if citation.is_none() =>
            {
                Some(self.input.citation(CitationRef::Finding(*id))?.span())
            }
            _ => citation.map(|quote| quote.span()),
        };
        Ok(Attribution {
            agent,
            basis: step.basis,
            span: evidence,
        })
    }

    fn bind_quantity(
        &self,
        quantity: &CandidateQuantity,
        span: Span,
    ) -> Result<Quantity, AdmissionReason> {
        let parts = quantity.parts();
        let (of, entity_span) = match &parts.of {
            Some(CandidateQuantityOf::Entity(reference)) => {
                let cited = |citation| match citation {
                    Citation::Span(span) => Some(span),
                    _ => None,
                };
                // A referent kept as its words measures no entity; its words
                // still cite what the amount is of.
                match self.bind_any_reference(reference, span)? {
                    BoundReferent::Entity { id, citation } => {
                        (Some(QuantityOf::Entity(id)), cited(citation))
                    }
                    BoundReferent::Words { citation, .. } => (None, cited(citation)),
                }
            }
            Some(CandidateQuantityOf::Role(role)) => (Some(QuantityOf::Role(role.clone())), None),
            None => (None, None),
        };
        let subset_of = parts
            .subset_of
            .map(|reference| {
                Ok(QuantityRef {
                    assertion: self.reference(reference.assertion)?,
                    ordinal: reference.ordinal,
                })
            })
            .transpose()?;
        let quote = |citation| self.input.citation(citation).map(|quote| quote.span());
        Quantity::new(
            QuantityParts {
                value: parts.value.clone(),
                unit: parts.unit.clone(),
                property: parts.property.clone(),
                of,
                bound: parts.bound,
                subset_of,
                inferred: parts.inferred,
                derived: parts.derived,
                spans: QuantitySpans {
                    value: parts.spans.value.map(quote).transpose()?,
                    unit: parts.spans.unit.map(quote).transpose()?,
                    of: entity_span.or(parts.spans.of.map(quote).transpose()?),
                },
            },
            self.input.text(),
        )
        .map_err(value_refusal)
    }

    fn bind_time(
        &self,
        proposed: &ProposedTime,
        assertion_span: Span,
    ) -> Result<(AssertionTime, Option<AdmissionDiagnosticKind>), AdmissionReason> {
        let time = proposed.value();
        let quote = proposed
            .citation()
            .map(|citation| self.input.citation(citation))
            .transpose()?;
        if quote.map(|quote| quote.span()) != time.span() {
            return Err(AdmissionReason::InvalidCitation);
        }
        time.validate_for_text(self.input.text())
            .map_err(|_| AdmissionReason::InvalidCitation)?;
        let (anchor, issue) = match proposed.usage() {
            ProposedTimeUse::Standalone => return Ok((time.clone(), None)),
            ProposedTimeUse::Assertion {
                target,
                relation,
                offset,
            } => {
                let anchor = TimeAnchor::new(self.reference(*target)?, *relation, offset.clone())
                    .map_err(|_| AdmissionReason::InvalidTimeAnchor)?;
                (Some(anchor), None)
            }
            ProposedTimeUse::CreatedAt { .. } => {
                let span = time.span().unwrap_or(assertion_span);
                let issue = if self.input.reference_time_for(span).is_some() {
                    AdmissionDiagnosticKind::UnresolvedTimeAnchor
                } else {
                    AdmissionDiagnosticKind::MissingTimeAnchor
                };
                (None, time.value().is_none().then_some(issue))
            }
        };
        let anchored = AssertionTime::new(
            time.text().map(Into::into),
            time.span(),
            time.value().map(Into::into),
            time.precision(),
            time.zone().clone(),
            time.approximate(),
            anchor,
        )
        .map_err(|_| AdmissionReason::InvalidTimeAnchor)?;
        let anchored = match time.explanation() {
            Some(explanation) => anchored
                .with_explanation(
                    explanation.precision.into(),
                    explanation.anchor.map(Into::into),
                    explanation.reference,
                )
                .map_err(|_| AdmissionReason::InvalidTimeAnchor)?,
            None => anchored,
        };
        Ok((anchored, issue))
    }

    pub fn reference(&self, reference: CandidateRef) -> Result<AssertionId, AdmissionReason> {
        let key = self.input.key();
        match reference {
            CandidateRef::Local(id) if id != 0 => Ok(key.assertion_id(id)),
            CandidateRef::Scoped(id) if id.memory_id() != key.memory_id() => {
                Err(AdmissionReason::OutOfScopeReference)
            }
            CandidateRef::Scoped(id) if id.key() != key => Err(AdmissionReason::StaleReference),
            CandidateRef::Scoped(id) if id.ordinal() != 0 => Ok(id),
            _ => Err(AdmissionReason::InvalidReference),
        }
    }
}

/// Whether two entity-valued fillers of a fact bind the same entity from the
/// same cited words ([`AdmissionReason::SelfRelation`]). Every role and
/// circumstance counts but the mentions a fact carries beside its roles: an
/// unstructured record's `about` entities and `referent` qualifiers. Fillers
/// cited by an agent of the utterance or by inference cite no words, so they
/// are distinct mentions.
fn relates_a_mention_to_itself(roles: &[Role], circumstances: &[Circumstance]) -> bool {
    let mut bound: Vec<(EntityId, Span)> = Vec::new();
    let participants = roles
        .iter()
        .filter(|role| match role {
            Role::About(_) => false,
            Role::Qualifier { label, .. } => &**label != REFERENT_QUALIFIER,
            _ => true,
        })
        .map(Role::filler)
        .chain(circumstances.iter().map(Circumstance::filler));
    for filler in participants {
        let (Value::Entity { id, .. }, Citation::Span(cited)) = (&filler.value, filler.citation)
        else {
            continue;
        };
        if bound.contains(&(*id, cited)) {
            return true;
        }
        bound.push((*id, cited));
    }
    false
}

fn source_citation(role: CandidateSourceRole, span: Span) -> Result<Citation, AdmissionReason> {
    match role {
        CandidateSourceRole::Creator => Ok(Citation::Creator),
        CandidateSourceRole::Audience => Ok(Citation::PrimaryAudience),
        CandidateSourceRole::SegmentCreator
        | CandidateSourceRole::Organization
        | CandidateSourceRole::AudienceGroup => Ok(Citation::Span(span)),
        CandidateSourceRole::Source => Err(AdmissionReason::IncompatibleValue),
    }
}

/// Whether the field's value may be an entity: a participant, place or
/// qualifier slot other than a type label.
fn names_entity(field: &CandidateRole) -> bool {
    match field {
        CandidateRole::Slot { slot, .. } => matches!(
            slot,
            StructuralSlot::Subject
                | StructuralSlot::Object
                | StructuralSlot::Recipient
                | StructuralSlot::Participant
                | StructuralSlot::Origin
                | StructuralSlot::Destination
                | StructuralSlot::Location
        ),
        CandidateRole::Qualifier { label, .. } => label.as_ref() != "type",
        _ => false,
    }
}

/// Whether some run of at most [`MAX_KNOWN_NAME_WORDS`] words inside `span`
/// names exactly one entity the space knows (or this admission resolved).
pub fn names_known_entity(text: &str, span: Span, resolver: &dyn AdmissionResolver) -> bool {
    let Ok(argument) = span.slice(text) else {
        return false;
    };
    let words = word_spans(argument);
    (0..words.len()).any(|first| {
        (first..words.len().min(first + MAX_KNOWN_NAME_WORDS)).any(|last| {
            resolver
                .known_entity(&argument[words[first].0..words[last].1])
                .is_some()
        })
    })
}

/// How the composer marks the words of a composed holder: the record of the
/// holder's quoted words, the identity it declares, and the entity that
/// holds the holder in turn.
#[derive(Clone, Copy)]
struct HolderWords<'a> {
    naming: Naming,
    reference: Option<&'a CandidateReference>,
    anchor: Option<EntityId>,
}

/// The open type a source agent of the memory is proposed under, as
/// composition proposes it for every word referring to one: admission binds
/// it to the entity its source identity names, of whatever type that entity
/// holds.
fn source_agent_type() -> Option<AssertionEntityType> {
    AssertionEntityType::new(
        "source agent".into(),
        "agent identified in the memory envelope".into(),
        brain_core::nodes::EntityTypeResolution::Open,
    )
    .ok()
}

/// The citation a member of a speaker's group holds the group under: the
/// citation of its source role, and no words of the memory for a role that
/// cites none.
fn member_citation(role: CandidateSourceRole, span: Span) -> Citation {
    source_citation(role, span).unwrap_or(Citation::Inferred)
}

/// The entity scoping words cited at `cited`: the entity of the holder whose
/// filler shares the most bytes with them, the first among equals. Words
/// lying wholly inside a holder's own words are that holder, never what it
/// holds.
fn anchor_of(cited: Span, anchors: &[Anchor]) -> Option<EntityId> {
    let mut best: Option<(EntityId, u32)> = None;
    for anchor in anchors {
        let shared = overlap(anchor.filler, cited);
        if shared > 0 && !within(cited, anchor.quote) && best.is_none_or(|(_, most)| shared > most)
        {
            best = Some((anchor.entity, shared));
        }
    }
    best.map(|(entity, _)| entity)
}

/// The entity holding the composed holder `holder` in turn: the anchor of
/// its own words.
fn holder_anchor(holder: &CandidateHolder, anchors: &[Anchor]) -> Option<EntityId> {
    anchor_of(holder.quote(), anchors)
}

/// The composer's record of a composed holder's quoted words.
fn holder_reference<'a>(
    candidate: &'a AssertionCandidate,
    holder: &CandidateHolder,
) -> Option<&'a CandidateReference> {
    let quote = holder.quote();
    candidate
        .labelled_references()
        .find(|reference| reference.agent.is_none() && reference.span == Some(quote))
}

/// Whether `field` is a `referent` qualifier: words the fact mentions
/// beside its roles.
fn is_mention(field: &CandidateRole) -> bool {
    matches!(field, CandidateRole::Qualifier { label, .. } if &**label == REFERENT_QUALIFIER)
}

/// The key a described or open referent waits under; `None` for any other
/// reference and for an open referent kept as its words.
fn referent_key(reference: &CandidateEntityRef) -> Option<&ReferentKey> {
    match reference {
        CandidateEntityRef::Open(open) => open.key(),
        CandidateEntityRef::Finding(_)
        | CandidateEntityRef::Source(_)
        | CandidateEntityRef::Named(_)
        | CandidateEntityRef::Described(_)
        | CandidateEntityRef::Group(_) => None,
    }
}

/// The description the composer gives `entity`: the one beside its name, a
/// described referent's own description, or an open referent's key
/// description.
fn described_as(entity: &CandidateEntity) -> Option<&str> {
    match &entity.reference {
        CandidateEntityRef::Described(described) => Some(described.description()),
        CandidateEntityRef::Open(open) => open.key().and_then(ReferentKey::description),
        // A group's description is its identity, held by the group itself.
        CandidateEntityRef::Group(_) => None,
        CandidateEntityRef::Finding(_)
        | CandidateEntityRef::Source(_)
        | CandidateEntityRef::Named(_) => entity.description(),
    }
}

/// The word runs of `text` ([`word_spans`]), each folded as a name is.
fn folded_words(text: &str) -> Vec<String> {
    word_spans(text)
        .into_iter()
        .map(|(start, end)| crate::entity::ops::normalize_name(&text[start..end]))
        .collect()
}

/// Whether `spelling` is short enough to be a name: at most
/// [`MAX_KNOWN_NAME_WORDS`] words, the longest run a known name is matched
/// over. A longer spelling is a description and never an alias.
pub fn is_name_sized(spelling: &str) -> bool {
    word_spans(spelling).len() <= MAX_KNOWN_NAME_WORDS
}

/// Byte ranges of the word runs of `text`: maximal runs of letters and digits.
/// A name spans from the start of one run to the end of a later one, so
/// "payments-api" and "Dr. Imani" are each one candidate over two runs.
pub fn word_spans(text: &str) -> Vec<(usize, usize)> {
    let mut words = Vec::new();
    let mut open = None;
    for (index, character) in text.char_indices() {
        match (character.is_alphanumeric(), open) {
            (true, None) => open = Some(index),
            (false, Some(start)) => {
                words.push((start, index));
                open = None;
            }
            _ => {}
        }
    }
    if let Some(start) = open {
        words.push((start, text.len()));
    }
    words
}

/// The fillers a holder or a class may mark: each entity or literal filler
/// of a participant, place or qualifier slot, by position, with its cited
/// words.
fn held_fillers(fields: &[BoundField<'_>]) -> Vec<(usize, Span)> {
    fields
        .iter()
        .enumerate()
        .filter_map(
            |(index, field)| match (&field.value.value, field.value.citation) {
                (Value::Entity { .. } | Value::Literal(_), Citation::Span(span))
                    if names_entity(field.candidate) =>
                {
                    Some((index, span))
                }
                _ => None,
            },
        )
        .collect()
}

/// The filler a composed quote at `filler` marks, matched by overlap since
/// grounding may narrow a filler's cited words ("my ferrets" → "ferrets"):
/// the one sharing the most bytes with `filler`, the first among equals. A
/// filler cited wholly inside `holder` is the holder's own words, never what
/// it holds.
fn held_filler(
    filler: Span,
    holder: Option<Span>,
    fillers: &[(usize, Span)],
) -> Result<usize, MissingHolderEvidence> {
    let mut best: Option<(usize, u32)> = None;
    for &(index, cited) in fillers {
        let shared = overlap(cited, filler);
        let inside_holder = holder
            .is_some_and(|holder| holder.start() <= cited.start() && cited.end() <= holder.end());
        if shared > 0 && !inside_holder && best.is_none_or(|(_, most)| shared > most) {
            best = Some((index, shared));
        }
    }
    best.map(|(index, _)| index)
        .ok_or(MissingHolderEvidence::NoFiller)
}

/// The bytes two spans share.
fn overlap(left: Span, right: Span) -> u32 {
    left.end()
        .min(right.end())
        .saturating_sub(left.start().max(right.start()))
}

/// The position of the filler a holder quoted at `quote` marks, by role
/// structure alone: the composer attached the holder to the role quoted at
/// `filler`; its words lie inside the fact's quote at `fact` (or inside the
/// filler) and inside no other participant's words. Where the words stand
/// in the fact, their order and how many words lie between holder and held
/// never decide, so a prefix ("Velk's dog"), post-nominal ("the dog of
/// Velk", "el perro de Velk") or predicative ("犬はヴェクのです") possessor
/// binds alike.
fn holder_placement(
    quote: Span,
    fact: Span,
    filler: Span,
    fillers: &[(usize, Span)],
    fields: &[BoundField<'_>],
) -> Result<usize, MissingHolderEvidence> {
    if !(within(quote, fact) || within(quote, filler)) {
        return Err(MissingHolderEvidence::QuoteOutsideFact);
    }
    let held = held_filler(filler, Some(quote), fillers)?;
    if quote_of_another_role(quote, held, fields) {
        return Err(MissingHolderEvidence::QuoteOfAnotherRole);
    }
    Ok(held)
}

/// Whether `inner` lies wholly inside `outer`.
fn within(inner: Span, outer: Span) -> bool {
    outer.start() <= inner.start() && inner.end() <= outer.end()
}

/// Whether a holder's words share bytes with the words of a participant of
/// the fact (a subject, object or other structural slot) other than the
/// filler at `held` it marks. A qualifier naming a referent inside the held
/// words is no participant.
fn quote_of_another_role(quote: Span, held: usize, fields: &[BoundField<'_>]) -> bool {
    fields.iter().enumerate().any(|(index, field)| {
        index != held
            && matches!(field.candidate, CandidateRole::Slot { .. })
            && matches!(field.value.citation, Citation::Span(cited) if overlap(cited, quote) > 0)
    })
}

/// The holder's entity and the held referent, from the bound holder and the
/// filler it marks: the held entity, else the composer's name for the held
/// words, else the held words themselves ([`held_words`]).
fn holding_of(
    holder: &Value,
    held: &CitedValue,
    named: Option<&str>,
    text: &str,
    quote: Span,
) -> Result<(EntityId, StatementObject), MissingHolderEvidence> {
    let Value::Entity { id: holder, .. } = holder else {
        return Err(MissingHolderEvidence::NothingBound);
    };
    let object = match (&held.value, held.citation) {
        (Value::Entity { id, .. }, _) if id == holder => {
            return Err(MissingHolderEvidence::HoldsItself)
        }
        (Value::Entity { id, .. }, _) => StatementObject::Entity(*id),
        (Value::Literal(words), Citation::Span(cited)) => {
            let words = named
                .or_else(|| held_words(text, cited, quote, words))
                .ok_or(MissingHolderEvidence::UnnamedHeld)?;
            StatementObject::Value(StatementValue::Text(words.to_owned()))
        }
        (Value::Literal(_), _) => return Err(MissingHolderEvidence::UnnamedHeld),
        _ => return Err(MissingHolderEvidence::NoFiller),
    };
    Ok((*holder, object))
}

/// The words naming a held filler that the composer gave no name: its cited
/// words when the holder's quote lies outside them, else, when the quote
/// opens them, the words after the segmentation word the quote ends in
/// ("my pets" → "pets", "Velk's dog" → "dog"). Any other shape names
/// nothing.
fn held_words<'t>(text: &'t str, cited: Span, holder: Span, literal: &'t str) -> Option<&'t str> {
    if overlap(cited, holder) == 0 {
        return Some(literal);
    }
    if holder.start() > cited.start() || holder.end() >= cited.end() {
        return None;
    }
    let words = text.get(cited.start() as usize..cited.end() as usize)?;
    let holder_end = (holder.end() - cited.start()) as usize;
    let mut ranges = brain_core::word_ranges(words);
    let held = ranges
        .by_ref()
        .find(|word| word.end >= holder_end)
        .and_then(|word| {
            if word.start >= holder_end {
                Some(word.start)
            } else {
                ranges.next().map(|next| next.start)
            }
        })?;
    words.get(held..).map(str::trim_end)
}

/// The class the composer gives each entity filler, matched to the filler by
/// overlap like a holder; one class per entity, the first stated.
fn classes_of(
    candidate: &AssertionCandidate,
    fields: &[BoundField<'_>],
) -> Vec<(EntityId, EntityClass)> {
    let fillers = held_fillers(fields);
    let mut classes: Vec<(EntityId, EntityClass)> = Vec::new();
    for (filler, class) in candidate.classes() {
        let Ok(index) = held_filler(filler, None, &fillers) else {
            continue;
        };
        if let Value::Entity { id, .. } = fields[index].value.value {
            if !classes.iter().any(|(known, _)| *known == id) {
                classes.push((id, class.clone()));
            }
        }
    }
    classes
}

fn cited(value: Value, citation: Citation) -> CitedValue {
    CitedValue {
        value,
        citation,
        schema_role: None,
        reference: None,
    }
}

fn put_field(
    field: &CandidateRole,
    value: CitedValue,
    roles: &mut Vec<Role>,
    circumstances: &mut Vec<Circumstance>,
) -> Result<(), AdmissionReason> {
    use StructuralSlot::*;
    match field {
        CandidateRole::Content { question, .. } => roles.push(Role::Content {
            value,
            question: *question,
        }),
        CandidateRole::Reason { purpose, .. } => circumstances.push(Circumstance::Reason {
            value,
            purpose: *purpose,
        }),
        CandidateRole::Qualifier { label, .. } => roles.push(Role::Qualifier {
            label: label.clone(),
            value,
        }),
        CandidateRole::Slot { slot, .. } => match slot {
            Subject => roles.push(Role::Subject(value)),
            Object => roles.push(Role::Object(value)),
            Recipient => roles.push(Role::Recipient(value)),
            Participant => roles.push(Role::Participant(value)),
            Origin => roles.push(Role::Origin(value)),
            Destination => roles.push(Role::Destination(value)),
            Location => circumstances.push(Circumstance::Location(value)),
            Time => circumstances.push(Circumstance::Time(value)),
            Manner => circumstances.push(Circumstance::Manner(value)),
            Condition => circumstances.push(Circumstance::Condition(value)),
            Quantity => circumstances.push(Circumstance::Quantity(value)),
            About => roles.push(Role::About(value)),
            Content | Reason | Qualifiers => return Err(AdmissionReason::InvalidRoleShape),
        },
    }
    Ok(())
}

fn match_roles<'a>(
    definition: &'a AssertionPredicateDef,
    candidate: &AssertionCandidate,
    fields: &[BoundField<'_>],
) -> Result<Vec<Option<&'a AssertionRole>>, AdmissionDiagnosticKind> {
    use AdmissionDiagnosticKind::{DeclaredRoleMismatch, DeclaredValueMismatch};

    if !definition.kinds.contains(&candidate.parts().kind) {
        return Err(DeclaredRoleMismatch);
    }
    let mut assigned = vec![None; definition.roles.len()];
    let mut bindings = Vec::with_capacity(fields.len());
    for (filler, field) in fields.iter().enumerate() {
        let mut matches = definition
            .roles
            .iter()
            .enumerate()
            .filter(|(_, role)| {
                if let CandidateRole::Qualifier { label, .. } = field.candidate {
                    role.structural_slot() == StructuralSlot::Qualifiers && role.name == *label
                } else {
                    role.structural_slot() == field.candidate.slot()
                }
            })
            .peekable();
        if matches.peek().is_none() {
            bindings.push(None);
            continue;
        }
        let mut compatible = matches.filter(|(_, role)| matches_value(role, field));
        let (index, role) = compatible.next().ok_or(DeclaredValueMismatch)?;
        if compatible.next().is_some() || assigned[index].replace(filler).is_some() {
            return Err(DeclaredRoleMismatch);
        }
        bindings.push(Some(role));
    }
    for (index, role) in definition.roles.iter().enumerate() {
        let Some(filler) = assigned[index] else {
            if role.multiplicity == RoleMultiplicity::Required {
                return Err(DeclaredRoleMismatch);
            }
            continue;
        };
        let Some(target) = role.binding.and_then(|binding| binding.quantity_of) else {
            continue;
        };
        let target = usize::from(target.ordinal());
        let compatible = match (
            &fields[filler].value.value,
            assigned.get(target).copied().flatten(),
        ) {
            (Value::Quantity(quantity), Some(target_filler)) => match quantity.of() {
                Some(QuantityOf::Role(name)) => name == &definition.roles[target].name,
                Some(QuantityOf::Entity(id)) => {
                    matches!(&fields[target_filler].value.value, Value::Entity { id: target_id, .. } if id == target_id)
                }
                None => false,
            },
            _ => false,
        };
        if !compatible {
            return Err(DeclaredValueMismatch);
        }
    }
    Ok(bindings)
}

fn matches_value(role: &AssertionRole, field: &BoundField<'_>) -> bool {
    role.value_kinds
        .iter()
        .any(|kind| match (kind, &field.value.value) {
            (RoleValueKind::Entity(expected), Value::Entity { .. }) => {
                field.entity_type == Some(*expected)
            }
            (RoleValueKind::Quantity, Value::Quantity(_))
            | (RoleValueKind::Time, Value::Time(_))
            | (RoleValueKind::Assertion, Value::Assertion(_))
            | (RoleValueKind::Scalar(ScalarKind::Text), Value::Literal(_)) => true,
            (RoleValueKind::Scalar(ScalarKind::Number), Value::Literal(text)) => {
                QuantityValue::compare_decimals(text, text).is_ok()
            }
            (RoleValueKind::Scalar(ScalarKind::Bool), Value::Literal(text)) => {
                text.parse::<bool>().is_ok()
            }
            (RoleValueKind::Scalar(ScalarKind::Date), Value::Literal(text)) => is_civil_date(text),
            (RoleValueKind::Scalar(ScalarKind::Timestamp), Value::Literal(text)) => {
                text.parse::<i128>().is_ok()
            }
            (RoleValueKind::Enum(variants), Value::Literal(text)) => variants.contains(text),
            _ => false,
        })
}

fn is_civil_date(text: &str) -> bool {
    let [a, b, c, d, b'-', e, f, b'-', g, h] = text.as_bytes() else {
        return false;
    };
    [a, b, c, d, e, f, g, h].into_iter().all(u8::is_ascii_digit)
        && CivilDateTime::new(
            text[..4].parse().expect("four decimal digits"),
            text[5..7].parse().expect("two decimal digits"),
            text[8..].parse().expect("two decimal digits"),
            0,
            0,
            0,
            0,
        )
        .is_ok()
}

fn assertion_refusal(error: AssertionError) -> AdmissionReason {
    match error {
        AssertionError::Citation { .. } | AssertionError::TimeCitation => {
            AdmissionReason::InvalidCitation
        }
        AssertionError::SlotCardinality(_) | AssertionError::SlotKind(_) => {
            AdmissionReason::InvalidRoleShape
        }
        AssertionError::SlotValue { source, .. } | AssertionError::Predicate(source) => {
            value_refusal(source)
        }
        AssertionError::Time(_) => AdmissionReason::InvalidTimeAnchor,
        _ => AdmissionReason::InvalidAssertion,
    }
}

/// How the referent of words labelled `label` was decided, from the composed
/// filler and the value it bound to. Words that stay a literal are
/// unresolved. A deictic label is decided by the declared agent its words
/// are anchored to, whatever kind of entity reference they bound: a source
/// agent by itself, a speaker's group by its speaker, any other reference by
/// the agent its reference record declares, else by the agent the label
/// itself speaks from. Any other label is decided by the identity rule that
/// bound the words, else by the composer.
fn reference_resolution(
    label: ReferenceLabel,
    declared: Option<CandidateSourceRole>,
    composed: &CandidateSlot,
    bound: &Value,
) -> ReferenceResolution {
    match bound {
        Value::Entity { .. } => {}
        Value::Literal(_) | Value::Quantity(_) | Value::Time(_) | Value::Assertion(_) => {
            return ReferenceResolution::Generic
        }
    }
    let anchored = match composed {
        CandidateSlot::Entity(entity) => match &entity.reference {
            CandidateEntityRef::Source(agent) => Some(*agent),
            CandidateEntityRef::Group(group) => Some(group.speaker()),
            CandidateEntityRef::Finding(_)
            | CandidateEntityRef::Named(_)
            | CandidateEntityRef::Described(_)
            | CandidateEntityRef::Open(_) => None,
        },
        CandidateSlot::Literal { .. }
        | CandidateSlot::Quantity { .. }
        | CandidateSlot::Assertion { .. }
        | CandidateSlot::Time(_) => None,
    };
    match label_anchor(label) {
        Some(agent) => {
            ReferenceResolution::Declared(anchored.or(declared).map_or(agent, DeclaredAgent::from))
        }
        None => identity_rule(composed)
            .map_or(ReferenceResolution::Composer, ReferenceResolution::Identity),
    }
}

/// The declared agent a deictic label speaks from: the speaker, its group
/// and a narrator from the creator, a listener from the audience, a reader
/// from the group the content addresses; none for a label that does not
/// point at an agent of the utterance.
const fn label_anchor(label: ReferenceLabel) -> Option<DeclaredAgent> {
    match label {
        ReferenceLabel::Speaker | ReferenceLabel::SpeakerGroup | ReferenceLabel::Narrator => {
            Some(DeclaredAgent::Creator)
        }
        ReferenceLabel::Addressee => Some(DeclaredAgent::Audience),
        ReferenceLabel::Reader => Some(DeclaredAgent::AudienceGroup),
        ReferenceLabel::Named | ReferenceLabel::ProForm | ReferenceLabel::Described => None,
    }
}

/// The identity rule that bound a composed entity filler's words.
fn identity_rule(composed: &CandidateSlot) -> Option<brain_core::nodes::IdentityRule> {
    match composed {
        CandidateSlot::Entity(entity) => entity.identity_rule(),
        _ => None,
    }
}

fn value_refusal(error: ValueError) -> AdmissionReason {
    match error {
        ValueError::Citation { .. }
        | ValueError::CitationText(_)
        | ValueError::PredicateCitation
        | ValueError::EntityMentionCitation
        | ValueError::InferredEntity => AdmissionReason::InvalidCitation,
        _ => AdmissionReason::IncompatibleValue,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_bind_by_the_identity_the_composer_declares_whatever_their_label() {
        let record = |label, identity| CandidateReference {
            span: None,
            label,
            agent: None,
            identity,
        };
        // Clinical "the attending surgeon", legal "the defendant", ops "the
        // replica database", retail "the display shelf".
        for label in [
            ReferenceLabel::Described,
            ReferenceLabel::Named,
            ReferenceLabel::ProForm,
        ] {
            for (identity, expected) in [
                (RoleIdentity::Known, Naming::Known),
                (RoleIdentity::Members, Naming::Known),
                (RoleIdentity::Particular, Naming::Particular),
                (RoleIdentity::Generic, Naming::Generic),
            ] {
                assert_eq!(
                    Naming::of(Some(&record(label, identity))),
                    expected,
                    "{label:?} {identity:?}"
                );
            }
        }
        // Words naming an agent of the utterance are known whatever identity
        // the record carries; words with no record are unlabelled.
        for identity in RoleIdentity::ALL {
            assert_eq!(
                Naming::of(Some(&record(ReferenceLabel::Speaker, identity))),
                Naming::Known
            );
        }
        assert_eq!(Naming::of(None), Naming::Unlabelled);
        // Only a particular description folds; only a generic one creates no
        // person and binds no individual.
        assert!(Naming::Particular.folds_number());
        assert!(!Naming::Known.folds_number());
        assert!(!Naming::Generic.creates_person());
        assert!(!Naming::Generic.binds_individual());
        assert!(Naming::Unlabelled.binds_individual());
    }

    fn span(text: &str, quote: &str) -> Span {
        let start = text.find(quote).expect("quote in text");
        Span::new(start as u32, (start + quote.len()) as u32).unwrap()
    }

    fn entity(id: u8) -> Value {
        Value::Entity {
            id: EntityId::from_bytes([id; 16]),
            text: None,
            open_type: None,
        }
    }

    fn literal_at(text: &str, quote: &str) -> CitedValue {
        cited(
            Value::Literal(quote.into()),
            Citation::Span(span(text, quote)),
        )
    }

    #[test]
    fn a_role_reference_is_declared_by_its_agent_composed_by_its_name_or_unresolved() {
        let text = "I told Neria she won; he left";
        let source = CandidateSlot::Entity(CandidateEntity::new(
            CandidateEntityRef::Source(CandidateSourceRole::Creator),
            None,
            false,
        ));
        let named = CandidateSlot::Entity(
            CandidateEntity::named(span(text, "she"), "Neria", None).unwrap(),
        );
        let words = CandidateSlot::Literal {
            text: "he".into(),
            citation: CandidateCitation::Quote(CitationRef::Text(span(text, "he"))),
        };
        let he = Value::Literal("he".into());
        assert_eq!(
            reference_resolution(ReferenceLabel::Speaker, None, &source, &entity(1)),
            ReferenceResolution::Declared(DeclaredAgent::Creator)
        );
        assert_eq!(
            reference_resolution(ReferenceLabel::ProForm, None, &named, &entity(2)),
            ReferenceResolution::Composer
        );
        let mut short = CandidateEntity::named(span(text, "Neria"), "Neria Chen", None).unwrap();
        short.record_identity_rule(brain_core::nodes::IdentityRule::ShortForm);
        assert_eq!(
            reference_resolution(
                ReferenceLabel::Named,
                None,
                &CandidateSlot::Entity(short),
                &entity(2)
            ),
            ReferenceResolution::Identity(brain_core::nodes::IdentityRule::ShortForm),
            "words an identity rule bound record the rule"
        );
        // A deictic label over a binding of any other kind is decided by the
        // agent its label speaks from, never refused.
        assert_eq!(
            reference_resolution(ReferenceLabel::Speaker, None, &named, &entity(2)),
            ReferenceResolution::Declared(DeclaredAgent::Creator)
        );
        for label in [
            ReferenceLabel::ProForm,
            ReferenceLabel::Addressee,
            ReferenceLabel::Described,
        ] {
            assert_eq!(
                reference_resolution(label, None, &words, &he),
                ReferenceResolution::Generic,
                "{label:?}"
            );
        }
    }

    /// Every kind of entity reference composition produces, cited at `words`
    /// in `text`.
    fn every_reference_kind(text: &str, words: &str) -> Vec<CandidateSlot> {
        use brain_core::nodes::assertion_derivation::{DescribedReferent, OpenReferent};
        let at = span(text, words);
        let entity =
            |reference| CandidateSlot::Entity(CandidateEntity::new(reference, None, false));
        vec![
            entity(CandidateEntityRef::Finding(
                brain_core::nodes::assertion_derivation::SpanId(0),
            )),
            entity(CandidateEntityRef::Source(CandidateSourceRole::Creator)),
            CandidateSlot::Entity(CandidateEntity::named(at, words, None).unwrap()),
            entity(CandidateEntityRef::Described(
                DescribedReferent::new(at, ReferenceLabel::Described, words, None).unwrap(),
            )),
            entity(CandidateEntityRef::Open(
                OpenReferent::new(
                    words,
                    Some(at),
                    ReferenceLabel::Described,
                    ReferentKey::described(words).ok(),
                    None,
                )
                .unwrap(),
            )),
            entity(CandidateEntityRef::Group(
                GroupReferent::new(
                    Some(at),
                    ReferenceLabel::SpeakerGroup,
                    CandidateSourceRole::Creator,
                    None,
                    Vec::new(),
                )
                .unwrap(),
            )),
        ]
    }

    #[test]
    fn every_entity_reference_kind_under_every_label_records_a_valid_role_reference() {
        // Pharmacy, logistics and court texts: whatever kind of reference
        // bound an entity, the label it was composed under never refuses it.
        for (text, words) in [
            ("our pharmacy restocked the insulin", "our pharmacy"),
            ("the depot crew loaded the trailer", "the depot crew"),
            (
                "the clerk's office returned the filing",
                "the clerk's office",
            ),
        ] {
            for composed in every_reference_kind(text, words) {
                for label in ReferenceLabel::ALL {
                    for declared in [None, Some(CandidateSourceRole::Audience)] {
                        let resolution =
                            reference_resolution(label, declared, &composed, &entity(7));
                        assert!(
                            RoleReference::new(Some(span(text, words)), label, resolution).is_ok(),
                            "{text}: {label:?} {declared:?} {composed:?} → {resolution:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_holder_quote_lies_in_the_fact_wherever_the_language_places_it() {
        // Prefix, post-nominal and predicative possessors: the distance from
        // the held words never decides.
        for (text, fact, filler, quote) in [
            (
                "Jivara walked Velk's dog.",
                "Jivara walked Velk's dog",
                "dog",
                "Velk",
            ),
            (
                "I took my ferrets out.",
                "I took my ferrets out",
                "my ferrets",
                "my",
            ),
            (
                "Jivara walked the dog of Velk.",
                "Jivara walked the dog of Velk",
                "the dog",
                "Velk",
            ),
            (
                "Jivara paseó el perro de Velk.",
                "Jivara paseó el perro de Velk",
                "el perro",
                "Velk",
            ),
            ("犬はヴェクのです。", "犬はヴェクのです", "犬", "ヴェク"),
        ] {
            let (fact, filler, quote) = (span(text, fact), span(text, filler), span(text, quote));
            assert!(within(quote, fact) || within(quote, filler), "{text}");
        }
        let text = "Leah said Omar fixed the boat";
        let (fact, filler) = (span(text, "Omar fixed the boat"), span(text, "the boat"));
        let leah = span(text, "Leah");
        assert!(!within(leah, fact) && !within(leah, filler));
    }

    fn role_at(text: &str, slot: Option<StructuralSlot>, quote: &str) -> CandidateRole {
        role_over(text, slot, span(text, quote))
    }

    fn role_over(text: &str, slot: Option<StructuralSlot>, at: Span) -> CandidateRole {
        let value = CandidateSlot::Literal {
            text: at.slice(text).unwrap().into(),
            citation: CandidateCitation::Quote(CitationRef::Text(at)),
        };
        match slot {
            Some(slot) => CandidateRole::Slot { slot, value },
            None => CandidateRole::Qualifier {
                label: REFERENT_QUALIFIER.into(),
                value,
            },
        }
    }

    fn field_at<'r>(text: &str, candidate: &'r CandidateRole, quote: &str) -> BoundField<'r> {
        field_over(text, candidate, span(text, quote))
    }

    fn field_over<'r>(text: &str, candidate: &'r CandidateRole, at: Span) -> BoundField<'r> {
        BoundField {
            candidate,
            value: cited(
                Value::Literal(at.slice(text).unwrap().into()),
                Citation::Span(at),
            ),
            entity_type: None,
        }
    }

    #[test]
    fn a_holder_quoting_another_participants_words_is_no_possessor() {
        let text = "Omar sold the boat of Leah";
        let omar = role_at(text, Some(StructuralSlot::Subject), "Omar");
        let boat = role_at(text, Some(StructuralSlot::Object), "the boat of Leah");
        let leah = role_at(text, None, "Leah");
        let fields = [
            field_at(text, &omar, "Omar"),
            field_at(text, &boat, "the boat of Leah"),
            field_at(text, &leah, "Leah"),
        ];
        assert!(quote_of_another_role(span(text, "Omar"), 1, &fields));
        // The held filler's own words, and a referent named inside them, may
        // hold the possessor.
        assert!(!quote_of_another_role(span(text, "Leah"), 1, &fields));
    }

    #[test]
    fn a_holder_marks_the_filler_sharing_most_of_its_quote() {
        let text = "Velk's dog Zup chased my ferrets";
        let fillers = [
            (0, span(text, "Velk's dog Zup")),
            (1, span(text, "ferrets")),
            (2, span(text, "my")),
        ];
        let held =
            |filler, quote| held_filler(span(text, filler), Some(span(text, quote)), &fillers);
        // Grounding narrowed "my ferrets" to "ferrets": overlap still finds it.
        assert_eq!(held("my ferrets", "my"), Ok(1));
        assert_eq!(held("dog Zup", "Velk"), Ok(0));
        // A filler cited wholly inside the holder's words is the holder.
        assert_eq!(
            held_filler(span(text, "my"), Some(span(text, "my")), &fillers[2..]),
            Err(MissingHolderEvidence::NoFiller)
        );
        assert_eq!(held("chased", "my"), Err(MissingHolderEvidence::NoFiller));
        // The larger overlap wins; equals keep the first.
        let wide = [(0, span(text, "dog")), (1, span(text, "dog Zup"))];
        assert_eq!(held_filler(span(text, "dog Zup"), None, &wide), Ok(1));
        let tied = [(0, span(text, "dog")), (1, span(text, "dog"))];
        assert_eq!(held_filler(span(text, "dog"), None, &tied), Ok(0));
    }

    #[test]
    fn an_unbound_holder_or_one_holding_itself_files_no_holding() {
        let text = "I took my ferrets out";
        let quote = span(text, "my");
        let ferrets = literal_at(text, "my ferrets");
        assert_eq!(
            holding_of(&Value::Literal("his".into()), &ferrets, None, text, quote),
            Err(MissingHolderEvidence::NothingBound)
        );
        let itself = cited(entity(1), Citation::Span(span(text, "ferrets")));
        assert_eq!(
            holding_of(&entity(1), &itself, None, text, quote),
            Err(MissingHolderEvidence::HoldsItself)
        );
        assert_eq!(
            holding_of(
                &entity(1),
                &cited(entity(2), Citation::Creator),
                None,
                text,
                quote
            ),
            Ok((
                EntityId::from_bytes([1; 16]),
                StatementObject::Entity(EntityId::from_bytes([2; 16]))
            ))
        );
    }

    #[test]
    fn an_unnamed_held_filler_is_its_words_without_the_holders() {
        let words = |text: &str, filler, quote, named| {
            holding_of(
                &entity(1),
                &literal_at(text, filler),
                named,
                text,
                span(text, quote),
            )
            .map(|(_, held)| held)
        };
        let text_value =
            |words: &str| Ok(StatementObject::Value(StatementValue::Text(words.into())));
        assert_eq!(
            words("I fed my pets", "my pets", "my", None),
            text_value("pets")
        );
        assert_eq!(
            words("We met Velk's dog", "Velk's dog", "Velk", None),
            text_value("dog")
        );
        assert_eq!(
            words("I fed my pets", "pets", "my", None),
            text_value("pets")
        );
        assert_eq!(
            words("I fed my pets", "my pets", "my", Some("pets")),
            text_value("pets")
        );
        // A possessor after the held words, in any script.
        assert_eq!(
            words("Jivara paseó el perro de Velk", "el perro", "Velk", None),
            text_value("el perro")
        );
        assert_eq!(
            words("犬はヴェクのです", "犬", "ヴェク", None),
            text_value("犬")
        );
        assert_eq!(
            words("We met Velk’s dog", "Velk’s dog", "Velk", None),
            text_value("dog")
        );
        // A holder closing the filler's words leaves no clean name.
        assert_eq!(
            words("the pets of mine", "the pets of mine", "mine", None),
            Err(MissingHolderEvidence::UnnamedHeld)
        );
        assert_eq!(
            words("I fed my", "my", "my", None),
            Err(MissingHolderEvidence::UnnamedHeld)
        );
    }

    /// Words of one script and the separator between them: spaced Latin
    /// letters, or katakana joined by a particle.
    fn script_words() -> impl proptest::strategy::Strategy<Value = (Vec<String>, &'static str)> {
        use proptest::prelude::*;
        prop_oneof![
            (
                proptest::collection::hash_set("[a-zàâçéèêëîïôûùüÿñ]{2,7}", 6..10),
                Just(" ")
            ),
            (
                proptest::collection::hash_set("[ァ-ヶ]{2,5}", 6..10),
                Just("の")
            ),
        ]
        .prop_map(|(words, separator)| (words.into_iter().collect(), separator))
    }

    proptest::proptest! {
        /// A holder is bound iff the composer attached it to the held role
        /// and its words lie in the fact outside every other participant's
        /// words: moving it to any other such word of the fact, in any
        /// script, never changes the binding.
        #[test]
        fn a_holder_binds_by_role_structure_whatever_its_place_in_the_fact(
            (words, separator) in script_words(),
            picks in proptest::collection::vec(proptest::prelude::any::<proptest::sample::Index>(), 4),
        ) {
            let mut text = String::new();
            let mut spans = Vec::new();
            for word in &words {
                if !text.is_empty() {
                    text.push_str(separator);
                }
                let start = text.len() as u32;
                text.push_str(word);
                spans.push(Span::new(start, text.len() as u32).unwrap());
            }
            let at = |word: usize| spans[word];
            let count = words.len();
            // The fact quotes every word but the last; the last stands outside it.
            let fact = Span::new(0, at(count - 2).end()).unwrap();
            let outside = count - 1;
            let inside: Vec<usize> = (0..count - 1).collect();
            let held = *picks[0].get(&inside);
            let rest: Vec<usize> = inside.iter().copied().filter(|word| *word != held).collect();
            let participant = *picks[1].get(&rest);
            let free: Vec<usize> = rest.iter().copied().filter(|word| *word != participant).collect();
            let (first, second) = (*picks[2].get(&free), *picks[3].get(&free));

            let subject = role_over(&text, Some(StructuralSlot::Subject), at(participant));
            let object = role_over(&text, Some(StructuralSlot::Object), at(held));
            let fields = [
                field_over(&text, &subject, at(participant)),
                field_over(&text, &object, at(held)),
            ];
            let fillers = [(0, at(participant)), (1, at(held))];
            let place = |holder: usize| holder_placement(at(holder), fact, at(held), &fillers, &fields);

            proptest::prop_assert_eq!(place(first), Ok(1));
            proptest::prop_assert_eq!(place(first), place(second));
            proptest::prop_assert_eq!(
                place(participant),
                Err(MissingHolderEvidence::QuoteOfAnotherRole)
            );
            proptest::prop_assert_eq!(
                place(outside),
                Err(MissingHolderEvidence::QuoteOutsideFact)
            );
        }
    }

    /// One filler of a generated fact: where it stands, the entity it binds
    /// (none for a literal), and the word it cites (none for an agent of the
    /// utterance).
    #[derive(Clone, Copy, Debug)]
    enum Place {
        Subject,
        Object,
        Participant,
        Qualifier,
        Mention,
        About,
        Location,
    }

    fn generated_filler(
    ) -> impl proptest::strategy::Strategy<Value = (Place, Option<u8>, Option<u8>)> {
        use proptest::prelude::*;
        (
            prop_oneof![
                Just(Place::Subject),
                Just(Place::Object),
                Just(Place::Participant),
                Just(Place::Qualifier),
                Just(Place::Mention),
                Just(Place::About),
                Just(Place::Location),
            ],
            proptest::option::of(0u8..3),
            proptest::option::of(0u8..3),
        )
    }

    proptest::proptest! {
        /// A fact relates a mention to itself iff two of its participant
        /// fillers (every role and circumstance but `about` entities and
        /// `referent` mentions) bind one entity from one cited word,
        /// whatever their places, order and the other fillers.
        #[test]
        fn a_fact_relates_a_mention_to_itself_iff_two_participants_share_entity_and_words(
            fillers in proptest::collection::vec(generated_filler(), 0..7),
        ) {
            let filler = |id: Option<u8>, word: Option<u8>| CitedValue {
                value: id.map_or_else(|| Value::Literal("words".into()), entity),
                citation: word.map_or(Citation::Creator, |word| {
                    Citation::Span(Span::new(u32::from(word) * 4, u32::from(word) * 4 + 3).unwrap())
                }),
                schema_role: None,
                reference: None,
            };
            let mut roles = Vec::new();
            let mut circumstances = Vec::new();
            let mut participants = Vec::new();
            for &(place, id, word) in &fillers {
                let value = filler(id, word);
                match place {
                    Place::Subject => roles.push(Role::Subject(value)),
                    Place::Object => roles.push(Role::Object(value)),
                    Place::Participant => roles.push(Role::Participant(value)),
                    Place::Qualifier => roles.push(Role::Qualifier { label: "instrument".into(), value }),
                    Place::Mention => roles.push(Role::Qualifier { label: REFERENT_QUALIFIER.into(), value }),
                    Place::About => roles.push(Role::About(value)),
                    Place::Location => circumstances.push(Circumstance::Location(value)),
                }
                if !matches!(place, Place::Mention | Place::About) {
                    if let (Some(id), Some(word)) = (id, word) {
                        participants.push((id, word));
                    }
                }
            }
            let shared = participants
                .iter()
                .enumerate()
                .any(|(index, left)| participants[index + 1..].contains(left));
            proptest::prop_assert_eq!(relates_a_mention_to_itself(&roles, &circumstances), shared);
        }
    }
}
