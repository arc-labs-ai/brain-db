//! A cue's relation joined through what the cue states about a claim's end.
//!
//! A relation span whose senses no actual claim joins to a bound operand still
//! names a relation the space stores when a claim under the sense holds, at
//! one end, something the cue itself states: a bound operand, or a literal
//! whose every word the cue writes outside its other slots ("Who bumped the
//! deadline?" against a claim holding "the deadline"). The claim may deny,
//! plan or permit the relation; it still names the relation between its ends.

use std::collections::{BTreeMap, BTreeSet};

use brain_core::nodes::statement::{StatementObject, StatementValue};
use brain_core::{word_ranges, EntityId, PredicateId};

use crate::entity::ops::fold_name;
use crate::graph_step::{ReadInstant, StatedClaim, StepRead};
use crate::tables::entity::ENTITIES_TABLE;

use super::{
    InventoryBudget, InventoryLookupError, LinkEnd, RelationLink, ScopedRecallInventory,
    StatedText, StoredValue,
};

/// What a cue states outside a relation span: the entities its subject
/// spans bound, and its other words as the cue was folded.
#[derive(Clone, Copy, Debug)]
pub struct CueStatement<'c> {
    operands: &'c [EntityId],
    words: &'c BTreeSet<String>,
}

impl<'c> CueStatement<'c> {
    #[must_use]
    pub const fn new(operands: &'c [EntityId], words: &'c BTreeSet<String>) -> Self {
        Self { operands, words }
    }

    /// Whether the cue's subjects bound `entity`.
    #[must_use]
    pub fn holds(&self, entity: EntityId) -> bool {
        self.operands.contains(&entity)
    }

    /// Whether the cue writes `word`, folded, outside its subjects and the
    /// relation span.
    #[must_use]
    pub fn writes(&self, word: &str) -> bool {
        self.words.contains(word)
    }

    /// The end of `claim` the cue states, if any: the end holding a bound
    /// operand, else a literal object whose words, folded, are all among the
    /// cue's words.
    fn end(&self, claim: &StatedClaim) -> Option<LinkEnd> {
        if self.holds(claim.subject()) {
            return Some(LinkEnd::Subject);
        }
        match claim.object() {
            StatementObject::Entity(object) if self.holds(*object) => Some(LinkEnd::Object),
            StatementObject::Value(StatementValue::Text(text)) => {
                let folded = fold_name(text);
                let mut words = word_ranges(&folded).map(|word| &folded[word]).peekable();
                (words.peek().is_some() && words.all(|word| self.writes(word)))
                    .then_some(LinkEnd::Object)
            }
            _ => None,
        }
    }
}

#[derive(Default)]
struct StatedLinkEvidence {
    values: BTreeSet<StoredValue>,
    text: StatedText,
}

impl ScopedRecallInventory<'_> {
    /// The senses of `senses` a current claim names with an end `cue`
    /// states, whatever the claim affirms or how it holds, each with that end
    /// and the kinds of value its claims hold at the other end. One key range
    /// of the predicate index per sense, reading at most half the allowance
    /// left.
    ///
    /// # Errors
    /// [`InventoryLookupError::Exhausted`] once the allowance runs out or a
    /// sense holds more claims than it may read, and storage errors.
    pub fn lookup_stated_links(
        &self,
        senses: &[PredicateId],
        cue: CueStatement<'_>,
        at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        let mut links: BTreeMap<(PredicateId, LinkEnd), StatedLinkEvidence> = BTreeMap::new();
        if senses.is_empty() {
            return Ok(Vec::new());
        }
        let step = StepRead::new(
            self.txn,
            self.scope,
            at,
            crate::query_access::ReadAdmission::new(
                self.keys,
                self.admits_mention,
                self.admits_source,
            ),
        )?
        .with_source_cache(budget.probes_left());
        let entities = self.txn.open_table(ENTITIES_TABLE)?;
        let mut claims = Vec::new();
        for sense in senses {
            budget.probe()?;
            claims.clear();
            // As the operand join reads a range: half the allowance left, so
            // the stages after the relation keep the other half.
            let take = u32::try_from(budget.probes_left() / 2).unwrap_or(u32::MAX);
            let read = step.stated(*sense, take, &mut claims)?;
            budget.spend(read.lookups as usize)?;
            if read.more {
                return Err(InventoryLookupError::Exhausted);
            }
            for claim in &claims {
                let Some(end) = cue.end(claim) else {
                    continue;
                };
                let evidence = links.entry((*sense, end)).or_default();
                let far = match end {
                    LinkEnd::Subject => match claim.object() {
                        StatementObject::Entity(object) => Some(*object),
                        StatementObject::Value(value) => {
                            evidence.values.insert(StoredValue::of(value));
                            None
                        }
                        StatementObject::Memory(_) | StatementObject::Statement(_) => None,
                    },
                    LinkEnd::Object => {
                        if let StatementObject::Value(StatementValue::Text(text)) = claim.object() {
                            evidence.text.record(text, budget.max_span_bytes);
                        }
                        Some(claim.subject())
                    }
                };
                if let Some(far) = far {
                    if let Some(class) = self.entity_class(far, &entities, budget)? {
                        evidence.values.insert(StoredValue::Entity(class));
                    }
                }
                if end == LinkEnd::Subject && claim.event_at_unix_nanos().is_some() {
                    evidence.values.insert(StoredValue::Time);
                }
            }
        }
        Ok(links
            .into_iter()
            .map(|((predicate, end), evidence)| {
                RelationLink::new(predicate, end, evidence.values.into_iter().collect())
                    .with_stated_text(evidence.text)
            })
            .collect())
    }
}

#[cfg(all(test, not(miri)))]
#[path = "inventory_described_tests.rs"]
mod tests;
