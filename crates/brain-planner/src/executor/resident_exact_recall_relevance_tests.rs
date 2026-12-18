use std::collections::HashMap;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::tantivy_shard::tokenizer::lexical_terms;

use super::super::cue_terms::WeightedCue;
use super::super::StatementVectorWidth;
use super::{CosineScale, HitEvidence, QuestionSample, Relevance, RelevanceScan};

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
    let questions: Vec<(MemoryId, Vec<f32>)> = (0..6)
        .flat_map(|topic| {
            [0.8_f32, 0.7].map(|cos| (memory(topic as u64 + 1), prefix(&toward(topic, cos, 41))))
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
