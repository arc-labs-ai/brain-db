//! The cue terms that carry weight in one recall's lexical matching.
//!
//! A memory holds a term when its text holds it or when one of the documents
//! the recall's lanes search for it does: the facts it cites (subject,
//! predicate and object), the questions it answers, its occurrences and its
//! relationships. A term no document of any kind holds is the most specific
//! thing a cue asks about. A term held by half the space's memories or more tells no
//! memories apart (its Robertson–Spärck Jones relevance weight is not
//! positive; see [`Spread`]). Whenever the cue holds a term that tells them
//! apart or that no memory holds, the terms held by half the memories or more
//! carry no weight in any lexical match of the recall: memory text,
//! statements, derived documents and the relevance gate. A cue made only of
//! such common terms keeps them, and they never count as evidence that a hit
//! answers the cue ([`WeightedCue::coverage`]).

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
    let held = term_holders(&terms, &text, cap, |asked| {
        retriever
            .map(|retriever| {
                retriever.derived_term_holders(
                    SpaceAddress::new(namespace, space),
                    generation,
                    asked,
                    cap,
                )
            })
            .transpose()
            .unwrap_or_else(|error| {
                tracing::warn!(%error, "derived term holders unreadable; cue weighed by memory text");
                None
            })
            .unwrap_or_default()
    });
    let held: HashMap<&str, u64> = terms.iter().map(String::as_str).zip(held).collect();
    Ok(WeightedCue::weigh(cue, memories, |term| {
        held.get(term).copied().unwrap_or(0)
    }))
}

/// How many memories hold each of `terms`, in order: the larger of its text
/// count in `text` and the number of distinct memories whose derived documents
/// hold it, as `derived` counts them up to `cap`. A term the text of `cap`
/// memories (half the space) or more holds is [`Spread::Common`] with a zero
/// relevance weight however many derived documents hold it, so `derived` is
/// asked only for the terms under `cap`: the derived postings a cue reads are
/// those of its terms that can still tell memories apart.
fn term_holders(
    terms: &[String],
    text: &[u64],
    cap: NonZeroU64,
    derived: impl FnOnce(&[String]) -> Vec<u64>,
) -> Vec<u64> {
    let asked: Vec<String> = terms
        .iter()
        .zip(text)
        .filter(|(_, &held)| held < cap.get())
        .map(|(term, _)| term.clone())
        .collect();
    let counted = if asked.is_empty() {
        Vec::new()
    } else {
        derived(&asked)
    };
    let mut counted = counted.into_iter();
    terms
        .iter()
        .zip(text)
        .map(|(_, &held)| {
            if held < cap.get() {
                held.max(counted.next().unwrap_or(0))
            } else {
                held
            }
        })
        .collect()
}

/// One cue's terms after the space's statistics weighed them.
#[derive(Clone)]
pub struct WeightedCue {
    /// Analyzed terms, as the postings file them.
    index_terms: HashSet<String>,
    /// Surface terms, unstemmed, as lexical queries take them.
    query_terms: Vec<String>,
    /// Each distinct analyzed term's relevance weight in the space; empty
    /// when the space's statistics did not weigh the cue.
    weights: Vec<(String, f64)>,
}

impl WeightedCue {
    /// Every term of `cue` carries weight, and none has a relevance weight.
    pub fn unweighed(cue: &str) -> Self {
        Self {
            index_terms: lexical_terms(cue).into_iter().collect(),
            query_terms: lexical_query_terms(cue),
            weights: Vec::new(),
        }
    }

    /// Weighs `cue` against a space of `memories` memories. `holders` gives,
    /// for an analyzed term, how many of those memories hold it: at least as
    /// many as its text postings or its derived documents show.
    pub fn weigh(cue: &str, memories: u64, holders: impl Fn(&str) -> u64) -> Self {
        let mut cue_terms = Self::unweighed(cue);
        let mut weights: Vec<(String, f64)> = cue_terms
            .index_terms
            .iter()
            .map(|term| (term.clone(), relevance_weight(holders(term), memories)))
            .collect();
        weights.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        cue_terms.weights = weights;
        let spread = |term: &String| Spread::of(holders(term), memories);
        if !cue_terms
            .index_terms
            .iter()
            .any(|term| spread(term) != Spread::Common)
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

    /// The share of the cue's relevance weight that the analyzed terms
    /// `held` hold, in `[0, 1]`. `None` when the space did not weigh the cue
    /// or no cue term has a positive weight: then no term tells a memory that
    /// answers from one that does not.
    pub fn coverage(&self, held: &HashSet<String>) -> Option<f32> {
        let total: f64 = self.weights.iter().map(|(_, weight)| weight).sum();
        if total <= 0.0 {
            return None;
        }
        let covered: f64 = self
            .weights
            .iter()
            .filter(|(term, _)| held.contains(term))
            .map(|(_, weight)| weight)
            .sum();
        Some((covered / total) as f32)
    }
}

/// The Robertson–Spärck Jones relevance weight `ln((N − n + 0.5) / (n + 0.5))`
/// of a term `held` by `n` of `memories` memories, and zero where it is not
/// positive. A term no memory holds has the largest weight a space of that
/// size gives: it is the most specific thing the cue asks about.
fn relevance_weight(held: u64, memories: u64) -> f64 {
    let held = held.min(memories) as f64;
    let memories = memories as f64;
    ((memories - held + 0.5) / (held + 0.5)).ln().max(0.0)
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

    /// Contracts: a cue whose specific words no memory holds ("Australia",
    /// "capital") drops the words most memories hold, so the lexical lanes
    /// match nothing on "the"; an empty space weighs nothing.
    #[test]
    fn a_cue_whose_specific_terms_no_memory_holds_drops_its_common_terms_in_contracts() {
        let space = [
            "the lease ends in May",
            "the deploy failed on Friday",
            "the sensor read high",
        ];
        assert_eq!(surface(&weigh("the unknown", &space)), ["unknown"]);
        assert_eq!(surface(&weigh("the lease", &[])), ["lease", "the"]);
    }

    fn held(text: &str) -> std::collections::HashSet<String> {
        lexical_terms(text).into_iter().collect()
    }

    /// Clinical notes: a memory holding the cue's specific terms covers most of
    /// its weight, while memories sharing only the words most cues use cover
    /// little of an unrelated cue whose specific words no memory holds.
    #[test]
    fn coverage_counts_specific_terms_not_function_words_in_clinical_notes() {
        let space = [
            "Patient reports chest pain. Started amlodipine. What was started?",
            "After two weeks the patient's blood pressure dropped. What is the blood pressure?",
            "The capsule of the device is sealed. What is sealed?",
            "Sensor T-12 was recalibrated on Friday. When was the sensor recalibrated?",
            "The tenant must give 60 days notice. What notice must the tenant give?",
            "The deploy failed at 10:05. What failed?",
        ];
        let unrelated = weigh("What is the capital of Australia?", &space);
        for text in space {
            let share = unrelated.coverage(&held(text)).expect("weighed cue");
            assert!(share < 0.5, "{text}: {share}");
        }
        let asked = weigh("Which patient reports chest pain?", &space);
        let share = asked.coverage(&held(space[0])).expect("weighed cue");
        assert!(share >= 0.5, "{share}");
    }

    /// Spanish logistics notes: a cue made only of words most memories hold
    /// has no positive weight, so coverage says nothing either way.
    #[test]
    fn a_cue_of_common_words_has_no_coverage_in_spanish_logistics() {
        let space = [
            "El sensor del almacén marcó 37 grados.",
            "Priya dirige el almacén B.",
            "El camión del almacén llegó el lunes.",
        ];
        let cue = weigh("¿El almacén?", &space);
        assert_eq!(cue.coverage(&held(space[0])), None);
        assert_eq!(
            WeightedCue::unweighed("el sensor").coverage(&held(space[0])),
            None
        );
    }

    proptest::proptest! {
        /// Weighing a cue counts derived documents only for the terms the text
        /// of fewer than half the memories holds, and weighs every term exactly
        /// as a count of every term's derived documents would.
        #[test]
        fn derived_documents_are_read_only_for_terms_that_can_tell_memories_apart(
            memories in 1_u64..100_000,
            shares in proptest::collection::vec((0.0_f64..=1.5, 0.0_f64..=1.5), 1..16),
        ) {
            let cue: Vec<String> = (0..shares.len()).map(|at| format!("w{at}q")).collect();
            let cue = cue.join(" ");
            let mut terms = lexical_terms(&cue);
            terms.sort_unstable();
            terms.dedup();
            let cap = std::num::NonZeroU64::new(memories.div_ceil(2)).expect("memories");
            let count = |share: f64| ((share * memories as f64) as u64).min(memories);
            let text: Vec<u64> = shares.iter().take(terms.len()).map(|(at, _)| count(*at)).collect();
            let derived: Vec<u64> = shares
                .iter()
                .take(terms.len())
                .map(|(_, at)| count(*at).min(cap.get()))
                .collect();
            let mut asked = Vec::new();
            let held = super::term_holders(&terms, &text, cap, |terms_asked| {
                asked = terms_asked.to_vec();
                terms_asked
                    .iter()
                    .map(|term| derived[terms.iter().position(|t| t == term).expect("cue term")])
                    .collect()
            });
            let under_cap: Vec<String> = terms
                .iter()
                .zip(&text)
                .filter(|(_, &held)| held < cap.get())
                .map(|(term, _)| term.clone())
                .collect();
            proptest::prop_assert_eq!(&asked, &under_cap);
            let every: Vec<u64> = text.iter().zip(&derived).map(|(t, d)| *t.max(d)).collect();
            let weigh = |counts: &[u64]| {
                WeightedCue::weigh(&cue, memories, |term| {
                    terms.iter().position(|t| t == term).map_or(0, |at| counts[at])
                })
            };
            let (bounded, counted) = (weigh(&held), weigh(&every));
            proptest::prop_assert_eq!(&bounded.index_terms, &counted.index_terms);
            proptest::prop_assert_eq!(&bounded.query_terms, &counted.query_terms);
            proptest::prop_assert_eq!(&bounded.weights, &counted.weights);
        }
    }
}
