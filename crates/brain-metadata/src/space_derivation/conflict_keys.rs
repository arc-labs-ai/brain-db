//! The conflict keys of one prepared assertion set: the storage index entries
//! its resolution read in an order-dependent way ([`ResolutionTrace`]) and the
//! entries its effects write. Each key is the digest of the index key the
//! store itself holds: a name tag, an entity id, a predicate's registry name.

use brain_core::conflict_key::{ConflictKey, ConflictKeySet, ConflictKeys, ConflictKind};
use brain_core::nodes::assertion::MAX_QUANTITIES;
use brain_core::nodes::{PropertyValues, StateProperty};
use brain_core::{EntityId, EntityTypeId, PredicateId};

use crate::assertion_ports::{OwnerRefusal, PreparedAssertionSet};
use crate::entity::ops::{kind_qualified_tag, name_tag_of, EntityOpError};
use crate::entity::partial_names::name_words;
use crate::schema::predicate::OpenPredicateName;
use crate::tables::entity_mention::{EntityKeys, NameTag, TagGeneration};

use super::assertion_projection::{
    decode_assertion_effects, EntityCreation, ProjectedPredicate, ProjectedRelation,
};
use super::name_fold::FoldedName;
use super::{SpaceDerivationError, ASSERTION_LIMITS};

/// Most distinct keys one result carries: for every fact a set holds, its
/// predicate and statement cell and those of each amount it states. A result
/// over it carries the whole space.
pub const MAX_RESULT_KEYS: usize = ASSERTION_LIMITS.max_assertions * 2 * (1 + MAX_QUANTITIES);

fn digest(kind: ConflictKind, parts: &[&[u8]]) -> ConflictKey {
    let mut hash = blake3::Hasher::new_derive_key("brain:derivation-conflict-key");
    hash.update(&[kind as u8]);
    for part in parts {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    ConflictKey::from_digest(bytes)
}

/// The identity-tag entry `tag` of `entity_type`.
pub fn name_key(entity_type: EntityTypeId, tag: NameTag) -> ConflictKey {
    digest(
        ConflictKind::Name,
        &[&entity_type.raw().to_le_bytes(), &tag],
    )
}

/// The alias-tag entries `tag` of `entity_type`.
pub fn alias_key(entity_type: EntityTypeId, tag: NameTag) -> ConflictKey {
    digest(
        ConflictKind::Alias,
        &[&entity_type.raw().to_le_bytes(), &tag],
    )
}

/// The entries a spelling's lookup reads: its identity tag and its aliases.
pub fn spelling_keys(entity_type: EntityTypeId, tag: NameTag) -> [ConflictKey; 2] {
    [name_key(entity_type, tag), alias_key(entity_type, tag)]
}

/// The word entries of `spelling`'s words, each the tag of one word as a
/// part-of-name lookup compares it ([`name_words`]).
pub fn word_keys(
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    entity_type: EntityTypeId,
    spelling: &str,
) -> Result<Vec<ConflictKey>, EntityOpError> {
    name_words(spelling)
        .iter()
        .map(|word| {
            let tag = keys.name_tag(generation, entity_type, word)?;
            Ok(digest(
                ConflictKind::Word,
                &[&entity_type.raw().to_le_bytes(), &tag],
            ))
        })
        .collect()
}

/// The fold entry of a description's name: the tag of its case and number
/// fold ([`FoldedName`]). Every creation writes it, and a description's vacant
/// name reads it, so two memories staging names that fold alike conflict.
pub fn fold_key(
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    entity_type: EntityTypeId,
    folded: &FoldedName,
) -> Result<ConflictKey, EntityOpError> {
    let tag = keys.name_tag(generation, entity_type, &folded.preimage())?;
    Ok(digest(
        ConflictKind::Word,
        &[&entity_type.raw().to_le_bytes(), &tag],
    ))
}

/// The kind entity `id` holds.
pub fn kind_key(id: EntityId) -> ConflictKey {
    digest(ConflictKind::Kind, &[&id.to_bytes()])
}

/// The claims about `subject` under the predicate named `predicate`.
pub fn cell_key(subject: EntityId, predicate: &CellPredicate) -> ConflictKey {
    let (tag, bytes): (u8, &[u8]) = match predicate {
        CellPredicate::Declared(id) => (0, &id.raw().to_le_bytes()),
        CellPredicate::Named(name) => (1, name.as_str().as_bytes()),
    };
    digest(ConflictKind::Cell, &[&subject.to_bytes(), &[tag], bytes])
}

/// The space's predicate registered under `name`.
pub fn vocab_key(name: &OpenPredicateName) -> ConflictKey {
    digest(ConflictKind::Vocab, &[name.as_str().as_bytes()])
}

/// The edge of the relation named `relation` between `from` and `to`.
pub fn edge_key(relation: &[u8], from: EntityId, to: EntityId) -> ConflictKey {
    digest(
        ConflictKind::Edge,
        &[relation, &from.to_bytes(), &to.to_bytes()],
    )
}

/// The predicate a cell is filed under, named before it has an id: a declared
/// predicate by its id, an open sense or a stated property by the registry
/// name it is coined under.
pub enum CellPredicate {
    Declared(PredicateId),
    Named(OpenPredicateName),
}

/// The keys of `prepared`: the reads and identity entries its resolution
/// traced, the open predicates it registers, the cells its statements,
/// amounts and holdings file, its edges, and the identity and word entries of
/// the entities it creates. Past
/// [`MAX_RESULT_KEYS`] the result carries the whole space.
pub fn result_keys(
    prepared: &PreparedAssertionSet,
    keys: &dyn EntityKeys,
) -> Result<ConflictKeys, SpaceDerivationError> {
    let mut set = ConflictKeySet::new(MAX_RESULT_KEYS);
    set.absorb(prepared.resolution_trace().keys());
    let effects = decode_assertion_effects(
        prepared.rows(),
        prepared.effects().encoded(),
        ASSERTION_LIMITS.max_bytes,
    )?;
    for replay in effects.assertions.iter() {
        let assertion = replay.row.assertion();
        let effects = &replay.effects;
        let named = match (assertion.property(), assertion.predicate()) {
            (Some(property), _) => Some(OpenPredicateName::property(property)),
            (None, Some(sense)) => Some(OpenPredicateName::new(
                sense.base_form(),
                sense.definition(),
            )),
            (None, None) => None,
        };
        if let Some(name) = &named {
            set.write(vocab_key(name));
        }
        for statement in effects.statement.iter().chain(&effects.shared) {
            let predicate = match statement.predicate {
                ProjectedPredicate::Declared(id) => CellPredicate::Declared(id),
                ProjectedPredicate::Open | ProjectedPredicate::Property => {
                    CellPredicate::Named(named.clone().ok_or(OwnerRefusal::EffectsMismatch)?)
                }
            };
            set.write(cell_key(statement.subject, &predicate));
        }
        for amount in &effects.amounts {
            let property = StateProperty::new(&amount.property, PropertyValues::One)
                .map_err(|_| OwnerRefusal::EffectsMismatch)?;
            let name = OpenPredicateName::property(&property);
            set.write(vocab_key(&name));
            set.write(cell_key(amount.holder, &CellPredicate::Named(name)));
        }
        for holding in &effects.holdings {
            set.write(cell_key(
                holding.holder,
                &CellPredicate::Declared(holding.predicate),
            ));
        }
        for edge in &effects.edges {
            let relation = match (&edge.relation, &named) {
                (ProjectedRelation::Declared(id), _) => id.raw().to_le_bytes().to_vec(),
                (ProjectedRelation::Sense, Some(name)) => name.as_str().as_bytes().to_vec(),
                (ProjectedRelation::Sense, None) => Vec::new(),
            };
            set.write(edge_key(&relation, edge.from, edge.to));
        }
        for mention in &effects.mentions {
            if let Some(creation) = &mention.creation {
                creation_keys(&mut set, keys, prepared.tag_generation(), creation)?;
            }
        }
    }
    for participant in &effects.participants {
        if let Some(creation) = &participant.creation {
            creation_keys(&mut set, keys, prepared.tag_generation(), creation)?;
        }
    }
    Ok(set.finish())
}

/// The identity, word and fold entries a new entity takes.
fn creation_keys(
    set: &mut ConflictKeySet,
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    creation: &EntityCreation,
) -> Result<(), EntityOpError> {
    let tag = match &creation.qualified_by {
        Some(kind) => kind_qualified_tag(
            keys,
            generation,
            creation.entity_type,
            &creation.spelling,
            kind,
        )?,
        None => name_tag_of(keys, generation, creation.entity_type, &creation.spelling)?,
    };
    set.write(name_key(creation.entity_type, tag));
    for key in word_keys(keys, generation, creation.entity_type, &creation.spelling)? {
        set.write(key);
    }
    if let Some(folded) = FoldedName::of(&creation.spelling) {
        set.write(fold_key(keys, generation, creation.entity_type, &folded)?);
    }
    Ok(())
}
