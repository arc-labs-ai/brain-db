use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionReason, AssertionCandidate, AssertionId,
    AssertionPredicateDef, AssertionRole, CandidateAttribution, CandidateAttributionAgent,
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateHolder, CandidatePredicate,
    CandidateQuantity, CandidateQuantityOf, CandidateRef, CandidateRole, CandidateSlot,
    CandidateSourceRole, CitationRef, DetectedSpan, DetectionLabelId, DowngradeReason, EntityClass,
    ProposedTime, ProposedTimeUse, RoleMultiplicity, RoleValueKind, ScalarKind, SlotDowngrade,
};
use brain_core::nodes::statement::{StatementObject, StatementValue};
use brain_core::nodes::{
    Assertion, AssertionEntityType, AssertionError, AssertionParts, AssertionPredicate,
    AssertionTime, Attribution, AttributionAgent, Circumstance, Citation, CitedValue,
    Determination, Fallback, Link, PredicateResolution, Quantity, QuantityOf, QuantityParts,
    QuantityRef, QuantitySpans, QuantityValue, ReferenceLabel, ReferenceResolution, ReferentNumber,
    Role, RoleReference, StructuralSlot, TimeAnchor, Value, ValueError,
};
use brain_core::time::{CivilDateTime, Span};
use brain_core::{EntityId, EntityTypeId, PredicateId};

use crate::assertion_ports::AdmissionInput;
use crate::space_assertion::REFERENT_QUALIFIER;

/// How the composer's labels mark the words naming a referent. The marking
/// decides whether a description may create an individual person and
/// whether its name resolves under the case and number fold.
///
/// - Chat "Leah called" (`named`) → `Proper`.
/// - Clinical note "Dr. Patel's nurse" (`described`, holder `Dr. Patel`) →
///   `Particular`; court record "The defendant appealed" (`described`, one,
///   definite) → `Particular`.
/// - Chat "friend said so" (`described`, name `friend`, no holder, no
///   determination) → `Bare`; clinical note "a nurse called" (one,
///   indefinite) → `Bare`; chat "my colleagues loved it" (several, holder
///   `my`) → `Bare`.
/// - Ticket "it leaks", it → payments-api (`pro_form`) → `Antecedent`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Naming {
    /// A proper name, or words a declared agent resolves: matched by its
    /// case fold, never stemmed.
    Proper,
    /// A description of one particular referent: the composer marks it as
    /// one definite individual, a holder marks whose it is, or, with no
    /// determination stated, its words carry more than its name.
    Particular,
    /// A description of no particular individual: the composer marks it as
    /// several individuals or as an indefinite or generic mention, or, with
    /// no determination stated and no holder, its words are its name alone
    /// ("friend", "woman", "person").
    Bare,
    /// Words standing for a referent named elsewhere, resolved by the name
    /// of that referent.
    Antecedent,
    /// Words the composer labels with no reference.
    Unlabelled,
}

impl Naming {
    /// Whether the words may create an entity of kind person: every marking
    /// but a bare description.
    #[must_use]
    pub const fn creates_person(self) -> bool {
        !matches!(self, Self::Bare)
    }

    /// Whether the name resolves under the case and number fold: a
    /// description's, never a proper name's.
    #[must_use]
    pub const fn folds_number(self) -> bool {
        matches!(self, Self::Particular | Self::Bare)
    }

    /// The marking of words the composer labels `label` with `determination`,
    /// citing `quote` and naming `name`, with or without a composed holder.
    ///
    /// A description of several individuals is bare even with a holder. A
    /// held description, or one the composer marks as one definite
    /// individual, is particular; an indefinite or generic one with no
    /// holder is bare. With no determination stated, a description is bare
    /// when its quoted words are exactly its name's words.
    #[must_use]
    pub fn of(
        label: Option<ReferenceLabel>,
        determination: Determination,
        held: bool,
        quote: &str,
        name: &str,
    ) -> Self {
        match label {
            None => Self::Unlabelled,
            Some(label) if label.is_deictic() => Self::Proper,
            Some(ReferenceLabel::Named) => Self::Proper,
            Some(ReferenceLabel::ProForm) => Self::Antecedent,
            Some(_) if determination.number == Some(ReferentNumber::Several) => Self::Bare,
            Some(_) if held || determination.is_particular() => Self::Particular,
            Some(_) if determination.is_general() => Self::Bare,
            Some(_) => {
                let words = crate::entity::partial_names::name_words;
                if words(quote) == words(name) {
                    Self::Bare
                } else {
                    Self::Particular
                }
            }
        }
    }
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
    holdings: Vec<BoundHolding>,
    dropped_holders: Vec<MissingHolderEvidence>,
    classes: Vec<(EntityId, EntityClass)>,
    holding: bool,
}

/// A referent the fact's words mark as having one of its fillers: "my
/// ferrets" by Velk → Velk holds the ferrets; "the lessee's deposit" → the
/// lessee holds the deposit. The holder is always a bound entity, never the
/// held referent itself.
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
    /// The holder resolves to no entity: an unresolved pro-form, a source
    /// role the memory does not name, or a name with no entity evidence.
    NothingBound,
    /// The holder is the held referent itself.
    HoldsItself,
    /// The held filler is no entity, and its only words are the holder's.
    UnnamedHeld,
}

/// A role's quoted words that refer to an entity without being its name: a
/// pronoun, relative or demonstrative word, place adverb or descriptive
/// phrase the composer resolved to the referent it named. The entity is
/// mentioned at `span` under `name`; the quoted words never become a
/// spelling of the entity.
#[derive(Clone, Debug)]
struct Reference {
    span: Span,
    name: Box<str>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ResolvedAlias {
    entity: EntityId,
    span: Span,
    spelling: Box<str>,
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

    /// The spelling an entity mention cited at `span` is recorded under: the
    /// referent's name when the quoted words there only refer to it, `None`
    /// when the quoted words are themselves a name of the entity.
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
}

struct BoundField<'a> {
    candidate: &'a CandidateRole,
    value: CitedValue,
    entity_type: Option<EntityTypeId>,
}

struct BoundEntity {
    value: CitedValue,
    entity_type: Option<EntityTypeId>,
    downgrade: Option<DowngradeReason>,
}

struct BoundPredicate<'a> {
    predicate: AssertionPredicate,
    fallback: Fallback,
    roles: Vec<Option<&'a AssertionRole>>,
}

impl<'a> AdmissionBindings<'a> {
    pub const fn new(input: &'a AdmissionInput<'a>, resolver: &'a dyn AdmissionResolver) -> Self {
        Self { input, resolver }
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
        let mut diagnostics = Vec::new();
        let mut downgrades = Vec::new();
        let mut aliases = Vec::new();
        let mut references = Vec::new();
        let mut fields = Vec::with_capacity(candidate.filler_count());
        for (index, field) in candidate.fields().enumerate() {
            let naming = self.role_naming(candidate, field);
            let (mut bound, reason, time_diagnostic) = self.bind_field(field, span, naming)?;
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
                        match entity.reference {
                            CandidateEntityRef::Finding(_) if is_name_sized(name) => {
                                aliases.push(ResolvedAlias {
                                    entity: *id,
                                    span: *span,
                                    spelling: name.into(),
                                });
                            }
                            // A detected name the composer gave the referent's
                            // name is another name of the entity, recorded as
                            // its spelling ("Bobby" for Robert Mensah).
                            CandidateEntityRef::Named(_)
                                if is_name_sized(surface) && self.detects_name_at(*span) => {}
                            CandidateEntityRef::Named(_) => references.push(Reference {
                                span: *span,
                                name: name.into(),
                            }),
                            CandidateEntityRef::Finding(_) | CandidateEntityRef::Source(_) => {}
                        }
                    }
                }
            }
            fields.push(bound);
        }
        let (holdings, dropped_holders) =
            self.bind_holdings(candidate, &fields, span, &mut references);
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
            holdings,
            dropped_holders,
            classes,
            holding: candidate.holding(),
        })
    }

    /// Binds each composed holder to the filler its quote marks and to the
    /// entity it names. A holder that fails any check files no holding and is
    /// reported with its reason; it never fails the fact.
    fn bind_holdings(
        &self,
        candidate: &AssertionCandidate,
        fields: &[BoundField<'_>],
        span: Span,
        references: &mut Vec<Reference>,
    ) -> (Vec<BoundHolding>, Vec<MissingHolderEvidence>) {
        let fillers = held_fillers(fields);
        let mut holdings: Vec<BoundHolding> = Vec::new();
        let mut dropped = Vec::new();
        for holder in candidate.holders() {
            let naming = self.holder_naming(candidate, holder);
            match self.bind_holding(holder, naming, fields, &fillers, span, references) {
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
        (holdings, dropped)
    }

    fn bind_holding(
        &self,
        holder: &CandidateHolder,
        naming: Naming,
        fields: &[BoundField<'_>],
        fillers: &[(usize, Span)],
        span: Span,
        references: &mut Vec<Reference>,
    ) -> Result<BoundHolding, MissingHolderEvidence> {
        let text = self.input.text();
        let (filler, quote) = (holder.filler(), holder.quote());
        if self.input.citation(CitationRef::Text(quote)).is_err() {
            return Err(MissingHolderEvidence::QuoteOutsideFact);
        }
        let field = &fields[holder_placement(quote, span, filler, fillers, fields)?];
        let entity = holder.holder();
        let bound = self
            .bind_entity(
                entity.reference,
                entity.resolved_name(),
                span,
                entity.proposed_type.as_ref(),
                naming,
            )
            .map_err(|_| MissingHolderEvidence::NothingBound)?;
        let named = match field.candidate.value() {
            CandidateSlot::Entity(entity) => entity.resolved_name(),
            _ => None,
        };
        let (holder_id, held) = holding_of(&bound.value.value, &field.value, named, text, quote)?;
        if let (CandidateEntityRef::Named(_), Some(name), Citation::Span(cited)) = (
            entity.reference,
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

    /// How the composer marks the words of the role `field`: the label of
    /// its words, whether a holder is composed for them, and whether they
    /// carry more than the referent's name.
    fn role_naming(&self, candidate: &AssertionCandidate, field: &CandidateRole) -> Naming {
        let cited = field
            .value()
            .citation()
            .and_then(|citation| self.input.citation(citation).ok());
        let span = cited.as_ref().map(|quote| quote.span());
        let reference = candidate.reference_of(field, span);
        let label = reference.map(|reference| reference.label);
        let determination =
            reference.map_or(Determination::UNSTATED, |reference| reference.determination);
        let held = span.is_some_and(|span| candidate.holder_of(span).is_some());
        let quote = cited.as_ref().map_or("", |quote| quote.text());
        let name = match field.value() {
            CandidateSlot::Entity(entity) => entity.resolved_name().unwrap_or(quote),
            _ => quote,
        };
        Naming::of(label, determination, held, quote, name)
    }

    /// How the composer marks the words of a composed holder: the label of
    /// the holder's quoted words; a holder has no holder of its own.
    fn holder_naming(&self, candidate: &AssertionCandidate, holder: &CandidateHolder) -> Naming {
        let quote = holder.quote();
        let reference = candidate
            .labelled_references()
            .find(|reference| reference.agent.is_none() && reference.span == Some(quote));
        let label = reference.map(|reference| reference.label);
        let determination =
            reference.map_or(Determination::UNSTATED, |reference| reference.determination);
        let text = self
            .input
            .citation(CitationRef::Text(quote))
            .map_or("", |cited| cited.text());
        let name = holder.holder().resolved_name().unwrap_or(text);
        Naming::of(label, determination, false, text, name)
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
        let (span, label) = match candidate.reference_of(field, cited) {
            Some(reference) => (reference.span, reference.label),
            None if identity_rule(field.value()).is_some()
                && matches!(value.value, Value::Entity { .. }) =>
            {
                (cited, ReferenceLabel::Named)
            }
            None => return Ok(None),
        };
        let resolution = reference_resolution(label, field.value(), &value.value);
        RoleReference::new(span, label, resolution)
            .map(Some)
            .map_err(value_refusal)
    }

    fn bind_field<'b>(
        &self,
        field: &'b CandidateRole,
        span: Span,
        naming: Naming,
    ) -> Result<
        (
            BoundField<'b>,
            Option<DowngradeReason>,
            Option<AdmissionDiagnosticKind>,
        ),
        AdmissionReason,
    > {
        let mut entity_type = None;
        let mut downgrade = None;
        let mut diagnostic = None;
        let value = match field.value() {
            CandidateSlot::Entity(reference) => {
                let bound = self.bind_entity(
                    reference.reference,
                    reference.resolved_name(),
                    span,
                    reference.proposed_type.as_ref(),
                    naming,
                )?;
                entity_type = bound.entity_type;
                downgrade = bound.downgrade;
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
                match (citation, names_entity(field)) {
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
                let (value, issue) = self.bind_time(time, span)?;
                diagnostic = issue;
                let citation = value.span().map_or(Citation::Inferred, Citation::Span);
                cited(Value::Time(Box::new(value)), citation)
            }
        };
        value
            .validate_for_text(self.input.text())
            .map_err(value_refusal)?;
        Ok((
            BoundField {
                candidate: field,
                value,
                entity_type,
            },
            downgrade,
            diagnostic,
        ))
    }

    fn bind_entity(
        &self,
        reference: CandidateEntityRef,
        name: Option<&str>,
        span: Span,
        proposed_type: Option<&AssertionEntityType>,
        naming: Naming,
    ) -> Result<BoundEntity, AdmissionReason> {
        let (evidence, spelling, citation, mention) = match reference {
            CandidateEntityRef::Finding(id) => {
                let quote = self.input.citation(CitationRef::Finding(id))?;
                let citation = Citation::Span(quote.span());
                let Some(finding) = self.input.entity_finding(quote) else {
                    if let Some(known) = self.known_named(quote.text(), name, citation) {
                        return Ok(known);
                    }
                    return Ok(BoundEntity {
                        value: cited(Value::Literal(quote.text().into()), citation),
                        entity_type: None,
                        downgrade: Some(DowngradeReason::MissingEntityEvidence),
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
            downgrade: Some(DowngradeReason::UnresolvedEntity),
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
        })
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
                match self
                    .bind_entity(*reference, None, agent_span, None, Naming::Unlabelled)?
                    .value
                    .value
                {
                    Value::Entity { id, .. } => AttributionAgent::Entity(id),
                    Value::Literal(text) => AttributionAgent::Literal(text),
                    _ => return Err(AdmissionReason::IncompatibleValue),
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
                    CandidateSourceRole::Organization | CandidateSourceRole::AudienceGroup => {
                        return Err(AdmissionReason::IncompatibleValue)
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
                let entity = self
                    .bind_entity(*reference, None, span, None, Naming::Unlabelled)?
                    .value;
                match entity.value {
                    Value::Entity { id, .. } => (
                        Some(QuantityOf::Entity(id)),
                        match entity.citation {
                            Citation::Span(span) => Some(span),
                            _ => None,
                        },
                    ),
                    _ => return Err(AdmissionReason::IncompatibleValue),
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
/// filler and the value it bound to: a deictic label by the declared agent it
/// binds, any other label by the identity rule that bound the words, else by
/// the composer, when it binds an entity; words that stay a literal are
/// unresolved.
fn reference_resolution(
    label: ReferenceLabel,
    composed: &CandidateSlot,
    bound: &Value,
) -> ReferenceResolution {
    match (composed, bound) {
        (
            CandidateSlot::Entity(CandidateEntity {
                reference: CandidateEntityRef::Source(agent),
                ..
            }),
            Value::Entity { .. },
        ) if label.is_deictic() => ReferenceResolution::Declared((*agent).into()),
        (_, Value::Entity { .. }) if !label.is_deictic() => identity_rule(composed)
            .map_or(ReferenceResolution::Composer, ReferenceResolution::Identity),
        _ => ReferenceResolution::Unresolved,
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
    use brain_core::nodes::DeclaredAgent;

    #[test]
    fn a_description_is_particular_only_when_one_and_definite_or_held_and_never_when_several() {
        let described = Some(ReferenceLabel::Described);
        let of = |number, definite| Determination { number, definite };
        let one = Some(ReferentNumber::One);
        let several = Some(ReferentNumber::Several);
        // (quote, name, determination, held, expected): clinical, legal, ops
        // and chat descriptions.
        for (quote, name, determination, held, expected) in [
            (
                "a nurse",
                "nurse",
                of(one, Some(false)),
                false,
                Naming::Bare,
            ),
            (
                "some engineers",
                "engineers",
                of(several, None),
                false,
                Naming::Bare,
            ),
            (
                "my colleagues",
                "colleagues",
                of(several, Some(true)),
                true,
                Naming::Bare,
            ),
            (
                "The defendant",
                "defendant",
                of(one, Some(true)),
                false,
                Naming::Particular,
            ),
            (
                "defendant",
                "defendant",
                of(one, Some(true)),
                false,
                Naming::Particular,
            ),
            (
                "Dr. Patel's nurse",
                "nurse",
                of(one, Some(true)),
                true,
                Naming::Particular,
            ),
            (
                "a friend of mine",
                "friend",
                of(one, Some(false)),
                true,
                Naming::Particular,
            ),
            // Unstated: today's word comparison decides.
            (
                "friend",
                "friend",
                Determination::UNSTATED,
                false,
                Naming::Bare,
            ),
            (
                "The defendant",
                "defendant",
                Determination::UNSTATED,
                false,
                Naming::Particular,
            ),
            (
                "the on-call engineer",
                "on-call engineer",
                of(one, None),
                false,
                Naming::Particular,
            ),
            (
                "engineer",
                "engineer",
                of(None, Some(true)),
                false,
                Naming::Bare,
            ),
        ] {
            assert_eq!(
                Naming::of(described, determination, held, quote, name),
                expected,
                "{quote} {determination:?} held={held}"
            );
        }
        // A proper name, a pro-form, a deictic label or no label is never
        // decided by its determination.
        for determination in [of(several, Some(false)), of(one, Some(true))] {
            for (label, expected) in [
                (Some(ReferenceLabel::Named), Naming::Proper),
                (Some(ReferenceLabel::Speaker), Naming::Proper),
                (Some(ReferenceLabel::ProForm), Naming::Antecedent),
                (None, Naming::Unlabelled),
            ] {
                assert_eq!(
                    Naming::of(label, determination, false, "Sam", "Sam"),
                    expected,
                    "{label:?} {determination:?}"
                );
            }
        }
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
            reference_resolution(ReferenceLabel::Speaker, &source, &entity(1)),
            ReferenceResolution::Declared(DeclaredAgent::Creator)
        );
        assert_eq!(
            reference_resolution(ReferenceLabel::ProForm, &named, &entity(2)),
            ReferenceResolution::Composer
        );
        let mut short = CandidateEntity::named(span(text, "Neria"), "Neria Chen", None).unwrap();
        short.record_identity_rule(brain_core::nodes::IdentityRule::ShortForm);
        assert_eq!(
            reference_resolution(
                ReferenceLabel::Named,
                &CandidateSlot::Entity(short),
                &entity(2)
            ),
            ReferenceResolution::Identity(brain_core::nodes::IdentityRule::ShortForm),
            "words an identity rule bound record the rule"
        );
        // A model label over the same binding never borrows another basis.
        assert_eq!(
            reference_resolution(ReferenceLabel::Speaker, &named, &entity(2)),
            ReferenceResolution::Unresolved
        );
        for label in [
            ReferenceLabel::ProForm,
            ReferenceLabel::Addressee,
            ReferenceLabel::Described,
        ] {
            assert_eq!(
                reference_resolution(label, &words, &he),
                ReferenceResolution::Unresolved,
                "{label:?}"
            );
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
}
