//! A memory's answered questions are stored in the derivation record and in
//! one sealed row each, as one byte per quantized value, and the contrast
//! questions they share once per source: a record keeps every question
//! exactly, and a malformed record is refused, never half-read.

use super::*;
use crate::space_derivation::hype::{
    decode_hype_questions, decode_vector_row, encode_contrast_row, encode_hype_questions,
    encode_vector_row, HypeQuestion, HypeVector,
};
use brain_core::nodes::assertion_derivation::{AnsweredQuestion, MAX_CONTRAST_QUESTIONS};
use brain_core::time::Span;

const WIDTH: usize = 256;

fn values(seed: i32) -> Vec<i8> {
    (0..WIDTH)
        .map(|lane| i8::try_from((lane as i32 * 37 + seed * 11) % 255 - 127).unwrap())
        .collect()
}

fn vector(contrast: usize) -> HypeVector {
    HypeVector::new(
        [7; 16],
        values(1),
        0.0071,
        (0..contrast)
            .map(|index| (values(index as i32 + 2), 0.0063 + index as f32 * 0.0001))
            .collect(),
    )
    .unwrap()
}

fn question(text: &str, vector: Option<HypeVector>) -> HypeQuestion {
    HypeQuestion::new(
        &AnsweredQuestion::new(text, Span::new(0, 12).unwrap()).unwrap(),
        vector,
    )
}

fn questions() -> Vec<HypeQuestion> {
    vec![
        question("What role did Priya Raman take?", Some(vector(3)))
            .with_entities(vec![
                EntityId::from_bytes([3; 16]),
                EntityId::from_bytes([4; 16]),
            ])
            .unwrap(),
        question("When did Priya Raman join?", Some(vector(3))),
        question("Who leads research?", None),
    ]
}

#[test]
fn a_derivation_record_keeps_every_question_its_vector_and_its_contrast_questions() {
    let questions = questions();
    let decoded = decode_hype_questions(&encode_hype_questions(&questions)).unwrap();
    assert_eq!(decoded, questions);
    let contrast: Vec<_> = decoded[0].vector().unwrap().contrast().collect();
    assert_eq!(contrast.len(), 3);
    assert_eq!(contrast[2], (values(4).as_slice(), 0.0065));
}

#[test]
fn a_question_row_stores_its_own_vector_whatever_contrast_its_source_carries() {
    for contrast in 0..=MAX_CONTRAST_QUESTIONS {
        let stored = encode_vector_row(Some(&vector(contrast)));
        assert_eq!(stored.len(), 1 + 16 + 2 + 4 + WIDTH);
        assert_eq!(decode_vector_row(&stored).unwrap(), Some(vector(0)));
    }
    assert_eq!(encode_vector_row(None), vec![0]);
    assert_eq!(decode_vector_row(&[0]).unwrap(), None);
}

#[test]
fn a_sources_contrast_questions_are_stored_once_however_many_questions_share_them() {
    for contrast in 0..=MAX_CONTRAST_QUESTIONS {
        let one = vec![question("Who?", Some(vector(contrast)))];
        let three: Vec<HypeQuestion> = ["Who?", "What?", "When?"]
            .into_iter()
            .map(|text| question(text, Some(vector(contrast))))
            .collect();
        let width = if contrast == 0 { 0 } else { WIDTH };
        assert_eq!(
            encode_contrast_row(&one).len(),
            2 + 2 + contrast * (4 + width)
        );
        assert_eq!(encode_contrast_row(&three), encode_contrast_row(&one));
        let record = |questions: &[HypeQuestion]| encode_hype_questions(questions).len();
        assert_eq!(
            record(&three) - record(&one),
            ["What?", "When?"]
                .iter()
                .map(|text| 4 + text.len() + 8 + 1 + 16 + 2 + 4 + WIDTH + 2)
                .sum::<usize>()
        );
    }
}

#[test]
fn questions_of_one_source_with_different_contrast_questions_are_refused() {
    let mixed = vec![
        question("Who?", Some(vector(2))),
        question("What?", Some(vector(1))),
    ];
    assert!(matches!(
        crate::space_derivation::hype::check_hype_questions(&mixed),
        Err(SpaceDerivationInvalid::Question)
    ));
}

#[test]
fn a_truncated_padded_or_mismatched_question_record_is_refused() {
    let record = encode_hype_questions(&questions());
    assert!(decode_hype_questions(&record[..record.len() - 1]).is_err());
    let mut padded = record.clone();
    padded.push(0);
    assert!(decode_hype_questions(&padded).is_err());

    let row = encode_vector_row(Some(&vector(1)));
    assert!(decode_vector_row(&row[..row.len() - 1]).is_err());
    let mut padded = row.clone();
    padded.push(0);
    assert!(decode_vector_row(&padded).is_err());
    let mut unknown_presence = row.clone();
    unknown_presence[0] = 2;
    assert!(decode_vector_row(&unknown_presence).is_err());
    let mut negative_scale = row;
    negative_scale[1 + 16 + 2..1 + 16 + 2 + 4].copy_from_slice(&(-1.0f32).to_bits().to_be_bytes());
    assert!(decode_vector_row(&negative_scale).is_err());

    let one = vec![question("Who?", Some(vector(MAX_CONTRAST_QUESTIONS)))];
    let mut sixth_contrast = encode_hype_questions(&one);
    let contrast = encode_contrast_row(&one);
    let count = sixth_contrast.len() - contrast.len() + 2;
    let over = u16::try_from(MAX_CONTRAST_QUESTIONS + 1).unwrap();
    sixth_contrast[count..count + 2].copy_from_slice(&over.to_be_bytes());
    sixth_contrast.extend_from_slice(&0.006f32.to_bits().to_be_bytes());
    sixth_contrast.extend(std::iter::repeat_n(0u8, WIDTH));
    assert!(decode_hype_questions(&sixth_contrast).is_err());
}

#[test]
fn a_record_of_three_questions_decodes_and_a_fourth_is_refused() {
    let three: Vec<HypeQuestion> = ["Who?", "What?", "When?"]
        .into_iter()
        .map(|text| question(text, Some(vector(MAX_CONTRAST_QUESTIONS))))
        .collect();
    let decoded = decode_hype_questions(&encode_hype_questions(&three)).unwrap();
    assert_eq!(decoded, three);

    let mut four = three;
    four.push(question("Where?", None));
    assert!(matches!(
        decode_hype_questions(&encode_hype_questions(&four)),
        Err(SpaceDerivationError::Invalid(
            SpaceDerivationInvalid::TooMany { limit: 3, .. }
        ))
    ));
}

#[test]
fn a_sources_questions_share_one_stored_contrast_row_that_forgetting_erases() {
    use crate::space_derivation::hype::{
        erase_hype_questions, hype_contrast_count, hype_question_count, hype_vector_page,
        replace_hype_questions,
    };

    let (_dir, db, id) = fixture();
    let text = "Priya Raman joined the research team as its lead.";
    let three: Vec<HypeQuestion> = ["Who leads research?", "What did Priya join?", "Who joined?"]
        .into_iter()
        .map(|text| question(text, Some(vector(3))))
        .collect();
    let txn = db.write_txn().unwrap();
    replace_hype_questions(
        &txn,
        identity(),
        scope(),
        id,
        text,
        Some(SUBJECT),
        &keys(),
        &three,
    )
    .unwrap();
    txn.commit().unwrap();

    let read = db.read_txn().unwrap();
    assert_eq!(hype_question_count(&read).unwrap(), 3);
    assert_eq!(hype_contrast_count(&read).unwrap(), 1);
    let page = hype_vector_page(&read, identity(), scope(), &keys(), None, 10).unwrap();
    assert_eq!(page.rows.len(), 3);
    for row in &page.rows {
        assert_eq!(
            row.vector,
            vector(3),
            "every question reads its source's contrast"
        );
    }
    drop(read);

    let txn = db.write_txn().unwrap();
    erase_hype_questions(&txn, scope(), id).unwrap();
    txn.commit().unwrap();
    let read = db.read_txn().unwrap();
    assert_eq!(hype_question_count(&read).unwrap(), 0);
    assert_eq!(hype_contrast_count(&read).unwrap(), 0);
}

mod stored_count {
    use super::*;
    use brain_core::nodes::assertion_derivation::MAX_ANSWERED_QUESTIONS;
    use proptest::prelude::*;

    proptest! {
        /// A derivation record keeps every question of a memory up to the
        /// configured count, each with its source's contrast questions, and
        /// refuses one more.
        #[test]
        fn a_record_stores_up_to_the_configured_count_of_questions(
            count in 0..=MAX_ANSWERED_QUESTIONS + 1,
            contrast in 0..=MAX_CONTRAST_QUESTIONS,
        ) {
            let questions: Vec<HypeQuestion> = (0..count)
                .map(|n| question(&format!("Question {n}?"), Some(vector(contrast))))
                .collect();
            let decoded = decode_hype_questions(&encode_hype_questions(&questions));
            if count <= MAX_ANSWERED_QUESTIONS {
                prop_assert_eq!(decoded.unwrap(), questions);
            } else {
                prop_assert!(decoded.is_err());
            }
        }
    }
}
