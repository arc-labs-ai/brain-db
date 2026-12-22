use std::collections::HashMap;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::tantivy_shard::tokenizer::lexical_terms;

use super::super::cue_terms::WeightedCue;
use super::super::StatementVectorWidth;
use super::{
    CosineScale, HitEvidence, QuestionSample, Relevance, RelevanceScan, SemanticRelevance,
    StatementVectorReads,
};
use crate::executor::resident_space_vectors::SampledQuestion;
use crate::executor::{quantize, reduce, QuantizedVector};

fn memory(slot: u64) -> MemoryId {
    MemoryId::from_raw(u128::from(slot))
}

/// A unit vector whose first 64 components lean toward axis `topic` by
/// `cos`, with the rest along a direction shared by every vector so the
/// prefix carries the whole signal.
fn toward(topic: usize, cos: f32, shared: usize) -> [f32; VECTOR_DIM] {
    let mut vector = [0.0; VECTOR_DIM];
    vector[shared] = (1.0 - cos * cos).sqrt();
    vector[topic] = cos;
    vector
}

fn prefix(vector: &[f32; VECTOR_DIM]) -> Vec<f32> {
    vector[..64].to_vec()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn sampled(source: MemoryId, vector: &[f32; VECTOR_DIM], contrast: &[f32]) -> SampledQuestion {
    SampledQuestion::new(source, prefix(vector), contrast)
}

fn weigh(cue: &str, texts: &[&str]) -> WeightedCue {
    let mut held: HashMap<String, u64> = HashMap::new();
    for text in texts {
        let terms: std::collections::HashSet<String> = lexical_terms(text).into_iter().collect();
        for term in terms {
            *held.entry(term).or_insert(0) += 1;
        }
    }
    WeightedCue::weigh(cue, texts.len() as u64, |term| {
        held.get(term).copied().unwrap_or(0)
    })
}

/// Six memories on six topics; each has two answered questions close to it.
/// A cue far from every memory and every question clears no hit, while a cue
/// close to one memory clears it — both judged on populations the scan
/// measured, with no cosine fixed in advance.
#[test]
fn an_unrelated_cue_answers_no_match_and_a_related_cue_matches_on_the_space_own_scale() {
    let width = StatementVectorWidth::new(64).expect("width");
    let memories: Vec<[f32; VECTOR_DIM]> = (0..6).map(|topic| toward(topic, 0.9, 40)).collect();
    let questions: Vec<SampledQuestion> = (0..6)
        .flat_map(|topic| {
            [0.8_f32, 0.7]
                .map(|cos| sampled(memory(topic as u64 + 1), &toward(topic, cos, 41), &[]))
        })
        .collect();
    let judge = |cue: [f32; VECTOR_DIM]| {
        let mut scan = RelevanceScan::new(QuestionSample::new(questions.clone()), &cue, width, 6)
            .expect("cue");
        for (at, vector) in memories.iter().enumerate() {
            scan.observe(memory(at as u64 + 1), vector);
        }
        let semantic = scan.finish();
        let cue_terms = WeightedCue::unweighed("");
        let evidence: Vec<HitEvidence> = (1..=6)
            .map(|slot| HitEvidence::judge(&semantic, &cue_terms, (memory(slot), None, false), &[]))
            .collect();
        (Relevance::of(&evidence, &semantic), evidence)
    };

    let (unrelated, evidence) = judge(toward(30, 0.95, 42));
    assert_eq!(unrelated, Relevance::NoMatch, "{evidence:?}");
    assert!(evidence.iter().all(|hit| hit.confidence() < 0.5));

    let (related, evidence) = judge(toward(2, 0.75, 43));
    assert_eq!(related, Relevance::Matched, "{evidence:?}");
    assert!(evidence[2].clears(), "{:?}", evidence[2]);
    assert!(!evidence[0].clears(), "{:?}", evidence[0]);
}

/// Confidence rises with the cosine and crosses one half between the two
/// populations, whatever their absolute level.
#[test]
fn confidence_rises_with_the_cosine_and_crosses_one_half_between_the_populations() {
    for shift in [0.0_f32, 0.3] {
        let answering: Vec<f32> = (0..20).map(|i| shift + 0.55 + i as f32 * 0.01).collect();
        let other: Vec<f32> = (0..200).map(|i| shift + 0.05 + i as f32 * 0.001).collect();
        let scale = CosineScale::new(answering, other).expect("both populations");
        let mut previous = 0.0;
        for step in 0..100 {
            let cosine = shift + step as f32 * 0.01;
            let confidence = scale.confidence(cosine);
            assert!(
                confidence >= previous,
                "{cosine}: {confidence} < {previous}"
            );
            previous = confidence;
        }
        assert!(scale.confidence(shift + 0.2) < 0.5);
        assert!(scale.confidence(shift + 0.6) >= 0.5);
        let floor = scale.floor().expect("a cosine clears");
        assert!(floor > shift + 0.2 && floor <= shift + 0.6, "{floor}");
    }
    assert_eq!(CosineScale::new(vec![0.5], Vec::new()), None);
}

/// Insurance notes: a paraphrased question whose cosine to its memory is
/// low still matches when the hit holds most of the cue's term weight, and a
/// structured hit matches on its own.
#[test]
fn term_coverage_or_a_structured_match_clears_a_hit_the_cosine_does_not_in_insurance_notes() {
    let texts = [
        "Coastline Mutual raised our car premium by 8% this year. How much did the premium rise?",
        "Our home policy number is HP-4471.",
        "The adjuster visited on Tuesday.",
        "We pay the premium monthly.",
    ];
    let cue = weigh(
        "By how much did Coastline Mutual raise the car premium?",
        &texts,
    );
    let semantic = {
        let scale = CosineScale::new(vec![0.6, 0.7, 0.8], vec![0.1, 0.15, 0.2, 0.3])
            .expect("both populations");
        super::SemanticRelevance {
            memory_scale: Some(scale),
            question_scale: None,
            cosines: [(memory(1), 0.12_f32), (memory(2), 0.1)]
                .into_iter()
                .collect(),
            ..super::SemanticRelevance::default()
        }
    };
    let covered = HitEvidence::judge(&semantic, &cue, (memory(1), None, false), &[texts[0]]);
    assert!(covered.memory.expect("scanned") < 0.5);
    assert!(covered.clears(), "{covered:?}");
    let other = HitEvidence::judge(&semantic, &cue, (memory(2), None, false), &[texts[1]]);
    assert!(!other.clears(), "{other:?}");
    assert_eq!(Relevance::of(&[other], &semantic), Relevance::NoMatch);
    let structured = HitEvidence::judge(&semantic, &cue, (memory(2), None, true), &[texts[1]]);
    assert_eq!(structured.confidence(), 1.0);
    assert_eq!(
        Relevance::of(&[other, structured], &semantic),
        Relevance::Matched
    );
}

/// A space whose answered questions measured no populations cannot tell an
/// unrelated cue from a paraphrase, so its recall keeps its hits unjudged.
#[test]
fn a_space_without_measured_populations_leaves_the_recall_unjudged() {
    let semantic = super::SemanticRelevance::default();
    let cue = WeightedCue::unweighed("what is the capital of australia");
    let hit = HitEvidence::judge(
        &semantic,
        &cue,
        (memory(1), None, false),
        &["the lease ends"],
    );
    assert_eq!(hit.confidence(), 0.0);
    assert_eq!(Relevance::of(&[hit], &semantic), Relevance::Unjudged);
    assert_eq!(Relevance::of(&[], &semantic), Relevance::Unjudged);
}

/// A space holding one memory: its three answered questions are the
/// population that answers alike, and their cosines to the memory's contrast
/// questions the population that does not. A cue its questions answer
/// matches and an unrelated cue answers no match, though no other memory
/// exists to measure the memory populations against.
#[test]
fn a_one_memory_space_matches_a_question_it_answers_and_answers_no_match_to_an_unrelated_one() {
    let width = StatementVectorWidth::new(64).expect("width");
    let questions: Vec<[f32; VECTOR_DIM]> = [0.8_f32, 0.75, 0.7]
        .iter()
        .map(|&cos| toward(0, cos, 41))
        .collect();
    let contrast = [0.08_f32, 0.12, 0.15];
    let judge = |cue: [f32; VECTOR_DIM], contrast: &[f32]| {
        let sample = QuestionSample::new(
            questions
                .iter()
                .map(|question| sampled(memory(1), question, contrast))
                .collect(),
        );
        let mut scan = RelevanceScan::new(sample, &cue, width, 1).expect("cue");
        scan.observe(memory(1), &toward(0, 0.9, 40));
        let semantic = scan.finish();
        let closest = questions
            .iter()
            .map(|question| dot(&prefix(&cue), &prefix(question)))
            .fold(f32::MIN, f32::max);
        let hit = HitEvidence::judge(
            &semantic,
            &WeightedCue::unweighed(""),
            (memory(1), Some(closest), false),
            &[],
        );
        (
            Relevance::of(&[hit], &semantic),
            hit,
            semantic.memory_scale().is_none(),
        )
    };

    let (related, hit, no_memory_scale) = judge(toward(0, 0.75, 43), &contrast);
    assert!(no_memory_scale, "one memory has no other memory to measure");
    assert_eq!(related, Relevance::Matched, "{hit:?}");
    let (unrelated, hit, _) = judge(toward(30, 0.95, 42), &contrast);
    assert_eq!(unrelated, Relevance::NoMatch, "{hit:?}");
    let (without_contrast, hit, _) = judge(toward(0, 0.75, 43), &[]);
    assert_eq!(without_contrast, Relevance::Unjudged, "{hit:?}");
}

/// Two memories hold two questions each, so each population has four
/// pairs and the populations do not overlap. A cue just above every pair
/// that does not answer lies far nearer that population than the answering
/// one and answers no match; a cue near the answering pairs matches. The
/// decision rests on where the cosine lies between them, not on how many
/// pairs each holds.
#[test]
fn a_few_memory_space_judges_a_cosine_between_its_populations_by_where_it_lies() {
    for (answering, other) in [(4, 4), (2, 4), (4, 2)] {
        let scale = CosineScale::new(
            [0.6_f32, 0.65, 0.7, 0.8][..answering].to_vec(),
            [0.0_f32, 0.05, 0.1, 0.15][..other].to_vec(),
        )
        .expect("both populations");
        assert!(
            scale.confidence(0.17) < 0.5,
            "{answering}/{other}: {}",
            scale.confidence(0.17)
        );
        assert!(
            scale.confidence(0.55) >= 0.5,
            "{answering}/{other}: {}",
            scale.confidence(0.55)
        );
        let floor = scale.floor().expect("a cosine clears");
        assert!(floor > 0.15 && floor < 0.6, "{answering}/{other}: {floor}");
        assert!(scale.confidence(floor) >= 0.5);
    }
}

/// One recall judged against a question scale alone: one hit whose closest
/// answered question lies at `cosine`.
fn judged_on_questions(scale: CosineScale, cosine: f32) -> (Relevance, HitEvidence) {
    let semantic = super::SemanticRelevance {
        memory_scale: None,
        question_scale: Some(scale),
        ..super::SemanticRelevance::default()
    };
    let hit = HitEvidence::judge(
        &semantic,
        &WeightedCue::unweighed(""),
        (memory(1), Some(cosine), false),
        &[],
    );
    (Relevance::of(&[hit], &semantic), hit)
}

/// The answering pairs of a space with `count` same-memory question pairs,
/// spread about 0.86.
fn answering_pairs(count: usize) -> Vec<f32> {
    [0.86_f32, 0.9, 0.82, 0.88, 0.84, 0.87][..count].to_vec()
}

/// A space whose contrast questions sit as close to its answered questions
/// as those questions sit to each other cannot tell a paraphrase below its
/// answering pairs from a question it does not answer: at one, two, three or
/// six answering pairs the paraphrase keeps its hit unjudged, never no match.
#[test]
fn a_paraphrase_below_a_tiny_answering_sample_overlapped_by_contrast_questions_is_unjudged() {
    let contrast = vec![0.95_f32, 0.88, 0.8, 0.62];
    for count in [1, 2, 3, 6] {
        let scale = CosineScale::new(answering_pairs(count), contrast.clone()).expect("scale");
        let (paraphrase, hit) = judged_on_questions(scale, 0.6985);
        assert!(!hit.clears(), "{count}: {hit:?}");
        assert!(hit.uncertain, "{count}: {hit:?}");
        assert_eq!(paraphrase, Relevance::Unjudged, "{count}: {hit:?}");
    }
}

/// A space whose answered questions sit far from its contrast questions
/// separates a cue unlike every answered question from one like them, at one,
/// two, three or six answering pairs: the unlike cue is no match, the like
/// one a match.
#[test]
fn a_cue_far_below_separated_populations_is_no_match_at_every_small_sample() {
    let contrast = vec![0.08_f32, 0.12, 0.1, 0.14];
    for count in [1, 2, 3, 6] {
        let scale = CosineScale::new(answering_pairs(count), contrast.clone()).expect("scale");
        let (unrelated, hit) = judged_on_questions(scale.clone(), 0.13);
        assert!(scale.refutes(0.13), "{count}: {hit:?}");
        assert_eq!(unrelated, Relevance::NoMatch, "{count}: {hit:?}");
        let (paraphrase, hit) = judged_on_questions(scale, 0.8);
        assert_eq!(paraphrase, Relevance::Matched, "{count}: {hit:?}");
    }
}

/// A scale of one answering pair and one other pair holds no degree of
/// freedom to estimate a spread, so it refutes no cosine and its recall stays
/// unjudged however far the cue lies.
#[test]
fn a_scale_of_two_pairs_refutes_no_cosine() {
    let scale = CosineScale::new(vec![0.9], vec![0.1]).expect("scale");
    assert!(!scale.refutes(-1.0));
    let (relevance, hit) = judged_on_questions(scale, 0.0);
    assert_eq!(relevance, Relevance::Unjudged, "{hit:?}");
}

/// Answering and contrast pairs at one identical cosine, as an embedder
/// near-tie gives: a cue just below them is not refuted, since cosines
/// closer than the pooling step are not told apart, while a cue far below
/// every pair is no match. A non-finite cosine is never refuted.
#[test]
fn identical_answering_and_contrast_cosines_refute_only_a_cue_far_below_them() {
    let scale = CosineScale::new(vec![0.8; 3], vec![0.8; 3]).expect("scale");
    let (near, hit) = judged_on_questions(scale.clone(), 0.795);
    assert_eq!(near, Relevance::Unjudged, "{hit:?}");
    let (far, hit) = judged_on_questions(scale.clone(), 0.3);
    assert_eq!(far, Relevance::NoMatch, "{hit:?}");
    assert!(!scale.refutes(f32::NAN));
}

/// The lower prediction bound widens as the answering sample shrinks: the
/// least cosine a scale refutes never rises when pairs are removed.
#[test]
fn the_refuted_region_shrinks_as_the_answering_sample_shrinks() {
    let contrast = vec![0.1_f32, 0.2, 0.15, 0.25];
    let highest_refuted = |count: usize| {
        let scale = CosineScale::new(answering_pairs(count), contrast.clone()).expect("scale");
        (0..=1000)
            .map(|step| step as f32 / 1000.0)
            .take_while(|&cosine| scale.refutes(cosine))
            .last()
            .unwrap_or(-1.0)
    };
    let mut previous = f32::MAX;
    for count in [6, 3, 2, 1] {
        let highest = highest_refuted(count);
        assert!(highest <= previous, "{count}: {highest} > {previous}");
        previous = highest;
    }
}

/// Cosines text-embedding-3-small measured at the 256-wide statement-vector
/// prefix for the live one-memory space "On 14 March 2026, Priya Raman joined
/// Halcyon Robotics as its head of research.": its two answered questions
/// ("When did Priya Raman join Halcyon Robotics?", "What role did Priya Raman
/// take at Halcyon Robotics?"), its two statements ("Priya Raman join Halcyon
/// Robotics", "Priya Raman role head of research") and two contrast questions
/// about the same person and organisation ("When did Priya Raman leave
/// Halcyon Robotics?", "What role did Priya Raman take at Vireo Labs?").
mod live {
    /// The cosine between the two answered questions.
    pub const QUESTION_PAIR: f32 = 0.9095;
    /// Each answered question to each contrast question.
    pub const QUESTION_CONTRAST: [f32; 4] = [0.921, 0.6752, 0.8862, 0.7585];
    /// Each answered question to each statement.
    pub const STATEMENT_ANSWERING: [f32; 4] = [0.9066, 0.5574, 0.8533, 0.6385];
    /// Each contrast question to each statement.
    pub const STATEMENT_CONTRAST: [f32; 4] = [0.8186, 0.5604, 0.6444, 0.6919];
    /// "Where does Priya Raman work?": its closest question and statement.
    pub const WORK: (f32, f32) = (0.6979, 0.7483);
    /// "What colour is the sky on Mars?".
    pub const MARS: (f32, f32) = (0.1052, 0.0806);
    /// "Where does Arjun Mehta work?".
    pub const ARJUN: (f32, f32) = (0.3517, 0.3504);
}

/// The live space's verdict on one hit whose closest question and statement
/// lie at `cue`, judged with the statement scale or without it.
fn judged_live(cue: (f32, f32), statements: bool) -> (Relevance, HitEvidence) {
    let question_scale =
        CosineScale::new(vec![live::QUESTION_PAIR], live::QUESTION_CONTRAST.to_vec());
    let statement_scale = CosineScale::new(
        live::STATEMENT_ANSWERING.to_vec(),
        live::STATEMENT_CONTRAST.to_vec(),
    );
    let semantic = if statements {
        SemanticRelevance {
            question_scale,
            statement_scale,
            statement_cosines: [(memory(1), cue.1)].into_iter().collect(),
            ..SemanticRelevance::default()
        }
    } else {
        SemanticRelevance {
            question_scale,
            ..SemanticRelevance::default()
        }
    };
    let hit = HitEvidence::judge(
        &semantic,
        &WeightedCue::unweighed(""),
        (memory(1), Some(cue.0), false),
        &[],
    );
    (Relevance::of(&[hit], &semantic), hit)
}

/// The live rung: two answered questions measure one answering pair that
/// sits above the paraphrase, so the questions alone leave it unjudged; its
/// closest statement lies among the pairs where a question meets a statement
/// of its memory, and the recall is a match.
#[test]
fn a_two_question_paraphrase_its_questions_cannot_judge_matches_on_its_statements() {
    let (questions_only, hit) = judged_live(live::WORK, false);
    assert_eq!(questions_only, Relevance::Unjudged, "{hit:?}");
    let (with_statements, hit) = judged_live(live::WORK, true);
    assert_eq!(with_statements, Relevance::Matched, "{hit:?}");
    assert!(
        hit.statement.is_some_and(|confidence| confidence >= 0.5),
        "{hit:?}"
    );
}

/// On the same live scales, a question on a subject the memory never mentions
/// is refuted on both and answers no match, and a question about another
/// person never clears the memory.
#[test]
fn an_unrelated_cue_or_one_about_another_person_never_matches_on_the_live_scales() {
    let (unrelated, hit) = judged_live(live::MARS, true);
    assert_eq!(unrelated, Relevance::NoMatch, "{hit:?}");
    let (other_person, hit) = judged_live(live::ARJUN, true);
    assert_ne!(other_person, Relevance::Matched, "{hit:?}");
    assert!(!hit.clears(), "{hit:?}");
}

/// A hit refuted on its question scale but not on its statement scale is not
/// refuted: the recall stays unjudged until every measured scale refutes it.
#[test]
fn a_hit_is_no_match_only_when_every_measured_scale_refutes_it() {
    let statement_scale = CosineScale::new(
        live::STATEMENT_ANSWERING.to_vec(),
        live::STATEMENT_CONTRAST.to_vec(),
    )
    .expect("scale");
    let unrefuted = (0..=1000)
        .map(|step| step as f32 / 1000.0)
        .find(|&cosine| {
            !statement_scale.refutes(cosine) && statement_scale.confidence(cosine) < 0.5
        })
        .expect("a cosine neither refuted nor cleared");
    let (verdict, hit) = judged_live((live::MARS.0, unrefuted), true);
    assert!(hit.uncertain && !hit.clears(), "{hit:?}");
    assert_eq!(verdict, Relevance::Unjudged, "{hit:?}");
}

const WIDTH: u16 = 64;

fn stored(vector: &[f32; VECTOR_DIM]) -> QuantizedVector {
    let width = StatementVectorWidth::new(WIDTH).expect("width");
    quantize(&reduce(vector, width).expect("prefix"))
}

/// Stored statement and contrast vectors by memory.
#[derive(Default)]
struct Stored {
    statements: HashMap<MemoryId, Vec<QuantizedVector>>,
    contrast: HashMap<MemoryId, Vec<QuantizedVector>>,
}

impl StatementVectorReads for Stored {
    type Error = std::convert::Infallible;

    fn statement_vectors(
        &self,
        memory: MemoryId,
        limit: usize,
    ) -> Result<Vec<QuantizedVector>, Self::Error> {
        Ok(self
            .statements
            .get(&memory)
            .map(|vectors| vectors.iter().take(limit).cloned().collect())
            .unwrap_or_default())
    }

    fn contrast_vectors(&self, memory: MemoryId) -> Vec<QuantizedVector> {
        self.contrast.get(&memory).cloned().unwrap_or_default()
    }
}

/// The relevance a scan of `questions` measures for `cue`, with the stored
/// vectors read for `hits`.
fn measured(
    questions: Vec<SampledQuestion>,
    cue: &[f32; VECTOR_DIM],
    stored: &Stored,
    hits: &[MemoryId],
) -> SemanticRelevance {
    let width = StatementVectorWidth::new(WIDTH).expect("width");
    let mut semantic = RelevanceScan::new(QuestionSample::new(questions), cue, width, 2)
        .expect("cue")
        .finish();
    let Ok(()) = semantic.measure_statements(stored, hits.iter().copied());
    semantic
}

/// One memory with one answered question, two statements and two contrast
/// questions measures two answering pairs (the question with each statement)
/// and four pairs that do not answer (each contrast question with each
/// statement); a hit's statement cosine is its closest statement's.
#[test]
fn a_question_pairs_with_each_statement_of_its_memory_and_contrast_questions_with_them() {
    let stored = Stored {
        statements: [(
            memory(1),
            vec![stored(&toward(0, 0.9, 40)), stored(&toward(1, 0.9, 40))],
        )]
        .into_iter()
        .collect(),
        contrast: [(
            memory(1),
            vec![stored(&toward(5, 0.9, 41)), stored(&toward(6, 0.9, 41))],
        )]
        .into_iter()
        .collect(),
    };
    let question = sampled(memory(1), &toward(0, 0.8, 41), &[0.2, 0.3]);
    let semantic = measured(vec![question], &toward(1, 0.95, 40), &stored, &[memory(1)]);
    let scale = semantic.statement_scale().expect("statement scale");
    assert_eq!((scale.answering(), scale.other()), (2, 4));
    let closest = semantic.statement_cosines[&memory(1)];
    let expected = dot(&prefix(&toward(1, 0.95, 40)), &prefix(&toward(1, 0.9, 40)));
    assert!((closest - expected).abs() < 0.02, "{closest} vs {expected}");
    let hit = HitEvidence::judge(
        &semantic,
        &WeightedCue::unweighed(""),
        (memory(1), None, false),
        &[],
    );
    assert_eq!(
        Relevance::of(&[hit], &semantic),
        Relevance::Matched,
        "{hit:?}"
    );
}

/// A memory whose composer proposed no question has no answered question of
/// its own; its statements are judged on the pairs the other memory measured.
#[test]
fn a_memory_without_questions_is_judged_on_the_pairs_other_memories_measured() {
    let stored = Stored {
        statements: [
            (memory(1), vec![stored(&toward(0, 0.9, 40))]),
            (
                memory(2),
                vec![stored(&toward(10, 0.9, 40)), stored(&toward(11, 0.9, 40))],
            ),
        ]
        .into_iter()
        .collect(),
        contrast: [(memory(2), vec![stored(&toward(20, 0.9, 41))])]
            .into_iter()
            .collect(),
    };
    let questions = vec![
        sampled(memory(2), &toward(10, 0.8, 41), &[0.1]),
        sampled(memory(2), &toward(11, 0.8, 41), &[0.1]),
    ];
    let semantic = measured(questions, &toward(0, 0.85, 41), &stored, &[memory(1)]);
    assert!(semantic.statement_scale().is_some());
    let hit = HitEvidence::judge(
        &semantic,
        &WeightedCue::unweighed(""),
        (memory(1), None, false),
        &[],
    );
    assert!(hit.statement_cosine.is_some(), "{hit:?}");
    assert_eq!(
        Relevance::of(&[hit], &semantic),
        Relevance::Matched,
        "{hit:?}"
    );
}

/// Without resident statement vectors (the statement set cold, of another
/// model, or the memory's statements not yet embedded) no statement scale is
/// measured and a hit is judged on its other evidence alone.
#[test]
fn without_stored_statement_vectors_a_hit_is_judged_on_its_questions_alone() {
    let question = sampled(memory(1), &toward(0, 0.8, 41), &[0.2, 0.3]);
    let semantic = measured(
        vec![question],
        &toward(0, 0.9, 40),
        &Stored::default(),
        &[memory(1)],
    );
    assert!(semantic.statement_scale().is_none());
    assert!(semantic.statement_cosines.is_empty());
    let hit = HitEvidence::judge(
        &semantic,
        &WeightedCue::unweighed(""),
        (memory(1), Some(0.75), false),
        &[],
    );
    assert_eq!((hit.statement_cosine, hit.statement), (None, None));
}
