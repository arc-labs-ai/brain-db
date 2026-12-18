//! The cue terms that carry weight in one recall's lexical matching.
//!
//! A memory holds a term when its text holds it or when one of its derived
//! documents does: the questions it answers, its occurrences and its
//! relationships. A term held by half the space's memories or more tells no
//! memories apart (its Robertson–Spärck Jones relevance weight is not
//! positive; see [`Spread`]). Whenever the cue holds a term that does tell them apart, the
//! terms that do not carry no weight in any lexical match of the recall:
//! memory text, statements, derived documents and the relevance gate. A cue
//! with no such term keeps every term.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use brain_core::{NamespaceId, SpaceId};
use brain_index::tantivy_shard::tokenizer::{lexical_query_terms, lexical_terms};
use brain_index::{LexicalGenerationIdentity, LexicalRetriever, SpaceAddress};
use brain_metadata::tables::lexical_postings::term_tells_apart;

use super::super::postings::{cue_term_postings, LexicalOverlay};
use super::{GenerationKeyError, RecallResult, SubjectDataKeys, SubjectId};

/// Weighs `cue` against the space's memories as the recall's transaction
/// sees them: their text postings in `source` with `overlay`'s pending writes
/// applied and, through `retriever`, the derived documents of `generation`.
/// A space whose term key does not open keeps every term; the lexical lane
/// reports that refusal itself. A derived index that cannot be read leaves
/// the text postings to weigh the cue.
pub fn weigh_cue<K: SubjectDataKeys>(
    source: &redb::ReadTransaction,
    cue: &str,
    keys: impl FnOnce(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    (namespace, space, generation): (NamespaceId, SpaceId, LexicalGenerationIdentity),
    (retriever, overlay): (Option<&dyn LexicalRetriever>, Option<LexicalOverlay<'_>>),
    checkpoint: impl FnMut() -> RecallResult<()>,
) -> RecallResult<WeightedCue> {
    let mut terms = lexical_terms(cue);
    terms.sort_unstable();
    terms.dedup();
    if terms.is_empty() {
        return Ok(WeightedCue::unweighed(cue));
    }
    let Some((memories, text)) = cue_term_postings(
        source,
        &terms,
        keys,
        (namespace.raw(), space),
        overlay,
        checkpoint,
    )?
    else {
        return Ok(WeightedCue::unweighed(cue));
    };
    let Some(cap) = NonZeroU64::new(memories.div_ceil(2)) else {
        return Ok(WeightedCue::unweighed(cue));
    };
    let derived = retriever
        .map(|retriever| {
            retriever.derived_term_holders(
                SpaceAddress::new(namespace, space),
                generation,
                &terms,
                cap,
            )
        })
        .transpose()
        .unwrap_or_else(|error| {
            tracing::warn!(%error, "derived term holders unreadable; cue weighed by memory text");
            None
        })
        .unwrap_or_default();
    let held: HashMap<&str, u64> = terms
        .iter()
        .enumerate()
        .map(|(at, term)| {
            let derived = derived.get(at).copied().unwrap_or(0);
            (term.as_str(), text[at].max(derived))
        })
        .collect();
    Ok(WeightedCue::weigh(cue, memories, |term| {
        held.get(term).copied().unwrap_or(0)
    }))
}

/// One cue's terms after the space's statistics weighed them.
#[derive(Clone)]
pub struct WeightedCue {
    /// Analyzed terms, as the postings file them.
    index_terms: HashSet<String>,
    /// Surface terms, unstemmed, as lexical queries take them.
    query_terms: Vec<String>,
}

impl WeightedCue {
    /// Every term of `cue` carries weight.
    pub fn unweighed(cue: &str) -> Self {
        Self {
            index_terms: lexical_terms(cue).into_iter().collect(),
            query_terms: lexical_query_terms(cue),
        }
    }

    /// Weighs `cue` against a space of `memories` memories. `holders` gives,
    /// for an analyzed term, how many of those memories hold it: at least as
    /// many as its text postings or its derived documents show.
    pub fn weigh(cue: &str, memories: u64, holders: impl Fn(&str) -> u64) -> Self {
        let mut cue_terms = Self::unweighed(cue);
        let spread = |term: &String| Spread::of(holders(term), memories);
        if !cue_terms
            .index_terms
            .iter()
            .any(|term| spread(term) == Spread::TellsApart)
        {
            return cue_terms;
        }
        let common: HashSet<String> = cue_terms
            .index_terms
            .iter()
            .filter(|term| spread(term) == Spread::Common)
            .cloned()
            .collect();
        cue_terms.index_terms.retain(|term| !common.contains(term));
        let mut query_terms = std::mem::take(&mut cue_terms.query_terms);
        query_terms.retain(|surface| cue_terms.carries_weight(surface));
        cue_terms.query_terms = query_terms;
        cue_terms
    }

    /// Whether a word of the cue carries weight: one of its analyzed terms
    /// does, or it analyzes to no term at all.
    pub fn carries_weight(&self, surface: &str) -> bool {
        let analyzed = lexical_terms(surface);
        analyzed.is_empty() || analyzed.iter().any(|term| self.index_terms.contains(term))
    }

    /// The analyzed terms that carry weight.
    pub fn index_terms(&self) -> &HashSet<String> {
        &self.index_terms
    }

    /// The surface terms that carry weight, sorted and distinct.
    pub fn query_terms(&self) -> &[String] {
        &self.query_terms
    }

    /// Whether no term carries weight.
    pub fn is_empty(&self) -> bool {
        self.query_terms.is_empty()
    }

    /// Whether `text` holds a term that carries weight.
    pub fn matches(&self, text: &str) -> bool {
        lexical_query_terms(text)
            .iter()
            .any(|term| self.query_terms.binary_search(term).is_ok())
    }
}

/// How a term spreads over a space's memories.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Spread {
    /// No memory holds it.
    Absent,
    /// Some memories hold it, fewer than half: its Robertson–Spärck Jones
    /// relevance weight is positive ([`term_tells_apart`]).
    TellsApart,
    /// Half the memories or more hold it: it is at least as likely in a
    /// memory that does not answer as in one that does.
    Common,
}

impl Spread {
    fn of(held: u64, memories: u64) -> Self {
        if held == 0 {
            Self::Absent
        } else if term_tells_apart(held, memories) {
            Self::TellsApart
        } else {
            Self::Common
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::WeightedCue;
    use brain_index::tantivy_shard::tokenizer::lexical_terms;

    /// How many of the listed memories hold each analyzed term; each text is
    /// one memory's text together with its answered questions.
    fn holders(texts: &[&str]) -> HashMap<String, u64> {
        let mut held = HashMap::new();
        for text in texts {
            let terms: std::collections::HashSet<String> =
                lexical_terms(text).into_iter().collect();
            for term in terms {
                *held.entry(term).or_insert(0) += 1;
            }
        }
        held
    }

    fn weigh(cue: &str, texts: &[&str]) -> WeightedCue {
        let held = holders(texts);
        WeightedCue::weigh(cue, texts.len() as u64, |term| {
            held.get(term).copied().unwrap_or(0)
        })
    }

    fn surface(cue: &WeightedCue) -> Vec<&str> {
        cue.query_terms().iter().map(String::as_str).collect()
    }

    /// Clinical notes: the words every answered question uses ("what",
    /// "was", "the") are held by half the memories, so only the clinical
    /// words of the cue carry weight, and a text sharing only those common
    /// words is no match.
    #[test]
    fn words_held_by_half_the_memories_carry_no_weight_in_clinical_notes() {
        let space = [
            "Patient reports chest pain. Started amlodipine. What was started? What did the patient report?",
            "After two weeks the patient's blood pressure dropped. What was the blood pressure? What did it drop to?",
            "Sensor T-12 was recalibrated on Friday. When was the sensor recalibrated?",
            "The tenant must give 60 days notice. What notice must the tenant give?",
            "The deploy failed at 10:05. What failed at 10:05?",
            "Leah moved to Denver. Where did Leah move?",
        ];
        let cue = weigh("What medication was the patient started on?", &space);
        assert_eq!(surface(&cue), ["medication", "on", "patient", "started"]);
        assert!(!cue.matches("When was the sensor recalibrated?"));
        assert!(cue.matches("What was the patient prescribed?"));
    }

    /// Logistics notes in Spanish: the same rule finds the question words of
    /// another language from the space's own memories.
    #[test]
    fn words_held_by_half_the_memories_carry_no_weight_in_spanish_logistics() {
        let space = [
            "El sensor del almacén marcó 37 grados. ¿Qué marcó el sensor?",
            "Priya dirige el almacén B. ¿Quién dirige el almacén?",
            "El camión del puerto llegó el lunes. ¿Qué día llegó el camión?",
            "La factura se pagó en marzo. ¿Cuándo se pagó la factura?",
            "El contrato del local vence en mayo. ¿Cuándo vence el contrato?",
            "Ana vive en Madrid. ¿Dónde vive Ana?",
        ];
        let cue = weigh("¿Quién dirige el almacén del sensor?", &space);
        assert_eq!(surface(&cue), ["almacén", "dirige", "quién", "sensor"]);
    }

    /// Legal notes in German: a cue made only of words most memories hold
    /// keeps every term, since none of them tells memories apart.
    #[test]
    fn a_cue_with_no_telling_term_keeps_every_term_in_german_legal_notes() {
        let space = [
            "Der Mieter kündigt den Vertrag. Wer kündigt den Vertrag?",
            "Der Vermieter akzeptiert die Frist. Wer akzeptiert die Frist?",
            "Der Vertrag endet im Mai. Wann endet der Vertrag?",
        ];
        let cue = weigh("Wer der", &space);
        assert_eq!(surface(&cue), ["der", "wer"]);
        let telling = weigh("Wer kündigt?", &space);
        assert_eq!(surface(&telling), ["kündigt"]);
    }

    /// A cue term no memory holds does not tell memories apart, and an empty
    /// space weighs nothing.
    #[test]
    fn absent_terms_and_empty_spaces_remove_nothing() {
        let space = [
            "the lease ends",
            "the deploy failed",
            "the sensor read high",
        ];
        assert_eq!(surface(&weigh("the unknown", &space)), ["the", "unknown"]);
        assert_eq!(surface(&weigh("the lease", &[])), ["lease", "the"]);
    }
}
