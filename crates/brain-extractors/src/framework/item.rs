//! Extractor output types.
//!
//! `ExtractedItem` is what `Extractor::run` emits before resolver
//! and persistence. Mentions carry qnames (not interned ids) so
//! the resolver can fail gracefully if the registry doesn't have
//! the target type yet.

use brain_core::StatementKind;
use brain_protocol::schema::StatementKindAst;
use serde::{Deserialize, Serialize};

/// Sum type covering all per-mention output kinds.
// The `Mention` suffix is the domain noun — every payload here is a
// span-level "mention" (vs. a resolved entity / statement / relation).
// Stripping the suffix would conflate the variants with the underlying
// resolved-form types of the same names elsewhere in `brain-core`.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExtractedItem {
    EntityMention(EntityMention),
    StatementMention(StatementMention),
    RelationMention(RelationMention),
    RoleClaim(Box<(StatementMention, brain_metadata::ClaimRoles)>),
    AnsweredQuestion {
        text: String,
        answer: brain_metadata::SourceSpan,
        extractor_id: u32,
    },
    HypotheticalQuestion {
        text: String,
        extractor_id: u32,
    },
}

impl ExtractedItem {
    #[must_use]
    pub fn confidence(&self) -> f32 {
        match self {
            Self::EntityMention(m) => m.confidence,
            Self::StatementMention(m) => m.confidence,
            Self::RelationMention(m) => m.confidence,
            Self::RoleClaim(claim) => claim.0.confidence,
            Self::AnsweredQuestion { .. } | Self::HypotheticalQuestion { .. } => 1.0,
        }
    }

    #[must_use]
    pub fn extractor_id(&self) -> u32 {
        match self {
            Self::EntityMention(m) => m.extractor_id,
            Self::StatementMention(m) => m.extractor_id,
            Self::RelationMention(m) => m.extractor_id,
            Self::RoleClaim(claim) => claim.0.extractor_id,
            Self::AnsweredQuestion { extractor_id, .. }
            | Self::HypotheticalQuestion { extractor_id, .. } => *extractor_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityMention {
    /// Canonical type qname e.g. `"fixture:Person"`. Resolver
    /// converts to `EntityTypeId` at persistence time.
    pub entity_type_qname: String,
    /// The matched text. UTF-8 slice of `memory.text[start..end]`.
    pub text: String,
    /// Byte-offset range within `memory.text`. UTF-8-safe; both
    /// ends fall on character boundaries.
    pub start: usize,
    pub end: usize,
    pub confidence: f32,
    pub extractor_id: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementMention {
    /// Statement kind on the mention wire: the `brain_core::StatementKind`
    /// byte plus one. 1=Fact, 2=Preference, 3=Event, 4=Attribute,
    /// 5=Relation, 6=Directive; 7 or above is a user-declared `Custom`
    /// kind (`StatementKind::FIRST_CUSTOM_BYTE` is 6). The kind set is
    /// open, so a consumer must not treat the six built-ins as
    /// exhaustive. The apply pass decodes this byte back by subtracting
    /// one, and a 0 decodes as Fact.
    pub kind: u8,
    /// Optional — extractor may not always extract subject inline.
    pub subject_text: Option<String>,
    /// Canonical predicate qname e.g. `"brain:prefers"`.
    pub predicate_qname: String,
    /// Optional — Memory / Statement object kinds carry no inline
    /// text.
    pub object_text: Option<String>,
    pub confidence: f32,
    pub extractor_id: u32,
    /// LLM's per-extraction statefulness signal. The extractor pipeline
    /// uses this verbatim for `brain:fact` wildcard-sink rows; for
    /// schema-declared predicates the registry's
    /// `PredicateDefinition.is_stateful` wins.
    pub is_stateful: bool,
    /// When true, the statement's subject is the *source memory itself*
    /// (`SubjectRef::Memory`), not an entity — `subject_text` is ignored.
    pub subject_is_memory: bool,
    /// When true, `object_text` names an entity (e.g. "Acme Corp", "Paris")
    /// and the apply pass resolves/mints it as an entity-object node; when
    /// false it's a literal value kept as text ("blue", "200"). The LLM tier
    /// sets this; a declared predicate's `object_type_constraint` overrides it,
    /// and an object already surfaced as an entity this cycle links regardless.
    pub object_is_entity: bool,
    /// Timestamp for a statement projected directly by an extractor.
    pub event_at_unix_nanos: Option<u64>,
    /// When true, the subject is the *writing space itself* — a first-person
    /// statement ("I prefer dark roast", "yo soy vegetariano", "私は…"). The LLM
    /// tier sets this from meaning, NOT a pronoun list, so it is language-neutral.
    /// The apply pass routes such statements to the space's self-entity
    /// (`EntityId::from(space_id)`) instead of dropping the first-person surface
    /// as non-referential.
    pub subject_is_self: bool,
    /// When true, the source text RETRACTS this prior fact ("not at Google
    /// anymore", "no longer drinks coffee"): the apply pass tombstones the
    /// matching current statement(s) for (subject, predicate, object) instead
    /// of creating a new row. The LLM sets this from meaning, not a keyword
    /// list.
    pub retract: bool,
}

impl StatementMention {
    /// Encode a mention kind as the core byte plus one, with Any emitted as Fact.
    #[must_use]
    pub fn kind_byte(kind: StatementKindAst) -> u8 {
        let kind = match kind {
            StatementKindAst::Fact | StatementKindAst::Any => StatementKind::Fact,
            StatementKindAst::Preference => StatementKind::Preference,
            StatementKindAst::Event => StatementKind::Event,
            StatementKindAst::Attribute => StatementKind::Attribute,
            StatementKindAst::Relation => StatementKind::Relation,
            StatementKindAst::Directive => StatementKind::Directive,
        };
        kind.as_u8() + 1
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationMention {
    /// Canonical relation-type qname e.g. `"example:managed_by"`.
    pub relation_type_qname: String,
    /// Required: relation mentions always carry both endpoints.
    pub subject_text: String,
    pub object_text: String,
    pub confidence: f32,
    pub extractor_id: u32,
}

/// Decodes one provider response against its compose window.
pub mod composition;
mod fact_quantity;
mod fact_time;
mod quote_locator;

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn em() -> EntityMention {
        EntityMention {
            entity_type_qname: "fixture:Person".into(),
            text: "Alice".into(),
            start: 0,
            end: 5,
            confidence: 0.7,
            extractor_id: 1,
        }
    }

    #[test]
    fn entity_mention_round_trips_serde_json() {
        let m = em();
        let s = serde_json::to_string(&ExtractedItem::EntityMention(m.clone())).unwrap();
        let back: ExtractedItem = serde_json::from_str(&s).unwrap();
        assert_eq!(back, ExtractedItem::EntityMention(m));
    }

    #[test]
    fn statement_mention_includes_optional_subject_object() {
        let m = StatementMention {
            kind: 2, // Preference
            subject_text: Some("Alice".into()),
            subject_is_memory: false,
            predicate_qname: "brain:prefers".into(),
            object_text: Some("async meetings".into()),
            confidence: 0.85,
            extractor_id: 2,
            is_stateful: true,
            object_is_entity: false,
            event_at_unix_nanos: None,
            subject_is_self: false,
            retract: false,
        };
        let s = serde_json::to_string(&ExtractedItem::StatementMention(m.clone())).unwrap();
        assert!(s.contains("\"subject_text\":\"Alice\""));
        assert!(s.contains("\"predicate_qname\":\"brain:prefers\""));
        let back: ExtractedItem = serde_json::from_str(&s).unwrap();
        assert_eq!(back, ExtractedItem::StatementMention(m));
    }

    #[test]
    fn relation_mention_requires_subject_and_object() {
        let m = RelationMention {
            relation_type_qname: "example:managed_by".into(),
            subject_text: "Bob".into(),
            object_text: "Priya".into(),
            confidence: 0.9,
            extractor_id: 3,
        };
        let s = serde_json::to_string(&ExtractedItem::RelationMention(m.clone())).unwrap();
        let back: ExtractedItem = serde_json::from_str(&s).unwrap();
        assert_eq!(back, ExtractedItem::RelationMention(m));
    }

    #[test]
    fn extracted_item_confidence_helper() {
        let item = ExtractedItem::EntityMention(em());
        assert!((item.confidence() - 0.7).abs() < 1e-6);
        assert_eq!(item.extractor_id(), 1);
    }
}
