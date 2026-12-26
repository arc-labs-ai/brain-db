use super::*;

fn labelled(text: &str, modality: &str) -> Modality {
    let mut row = fact(text);
    row["modality"] = json!(modality);
    let output = fixture(text, json!({"assertions": [row]}));
    assert!(rejections(&output).is_empty(), "{text}");
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("{text}")
    };
    candidate.parts().modality
}

#[test]
fn a_fact_the_composer_labels_asked_is_kept_as_asked_and_asserts_nothing() {
    let modality = labelled("Did Maria start metformin?", "asked");
    assert_eq!(modality, Modality::Asked);
    assert!(!modality.is_asserted());
}

#[test]
fn an_asked_label_holds_across_languages_and_scripts() {
    for text in [
        "¿Empezó María a tomar metformina?",
        "マリアさんはメトホルミンを飲み始めましたか。",
    ] {
        assert_eq!(labelled(text, "asked"), Modality::Asked, "{text}");
    }
}

#[test]
fn a_stated_fact_quoting_a_question_stays_asserted_whatever_its_punctuation() {
    let modality = labelled("The ticket title reads \"Is the valve open?\"", "actual");
    assert_eq!(modality, Modality::Actual);
    assert!(modality.is_asserted());
}
