use super::*;

/// The names the subject and object pro-forms of the fact `quote` resolve to.
fn resolved(text: &str, quote: &str, pro_forms: [(&str, &str); 2]) -> Vec<String> {
    let [(subject, subject_name), (object, object_name)] = pro_forms;
    let output = compose_after_turns(
        text,
        quote,
        json!([
            {"role": "subject", "quote": subject, "name": subject_name, "kind": "person", "ref": "pro_form"},
            {"role": "object", "quote": object, "name": object_name, "kind": "thing", "ref": "pro_form"}
        ]),
        &[],
    );
    assert!(rejections(&output).is_empty(), "{text}");
    role_names(&output, 0)
}

#[test]
fn a_pro_form_binds_a_name_written_against_its_neighbours_in_an_unspaced_script() {
    // A clinic note in Japanese, Chinese and Thai: the antecedent touches a
    // particle or the next word with no space between them.
    for (text, quote, pro_forms) in [
        (
            "マリア・ロペスはメトホルミンを始めた。彼女はそれをよく耐えている。",
            "彼女はそれをよく耐えている",
            [("彼女", "マリア・ロペス"), ("それ", "メトホルミン")],
        ),
        (
            "王小明开始服用二甲双胍。他对它耐受良好。",
            "他对它耐受良好",
            [("他", "王小明"), ("它", "二甲双胍")],
        ),
        (
            "มาเรียเริ่มกินเมตฟอร์มินแล้ว เธอทนมันได้ดี",
            "เธอทนมันได้ดี",
            [("เธอ", "มาเรีย"), ("มัน", "เมตฟอร์มิน")],
        ),
    ] {
        assert_eq!(
            resolved(text, quote, pro_forms),
            [pro_forms[0].1, pro_forms[1].1],
            "{text}"
        );
    }
}

#[test]
fn a_spaced_script_binds_whole_names_and_never_a_name_inside_a_longer_word() {
    let spanish = "Javier empezó metformina. Él la tolera bien.";
    assert_eq!(
        resolved(
            spanish,
            "Él la tolera bien",
            [("Él", "Javier"), ("la", "metformina")]
        ),
        ["Javier", "metformina"]
    );
    let english = "Mariah's mother started metformin. She tolerates it well.";
    assert_eq!(
        resolved(
            english,
            "She tolerates it well",
            [("She", "Maria"), ("it", "metformin")]
        ),
        ["metformin"],
        "Mariah is not Maria"
    );
}

#[test]
fn a_name_stands_as_words_only_where_no_word_continues_across_its_ends() {
    for (text, name, whole) in [
        ("Mariah started", "Maria", false),
        ("Maria's chart", "Maria", true),
        ("マリア・ロペスは始めた", "マリア・ロペス", true),
        ("DNA検査が役立つ", "DNA", true),
        ("王小明说", "王小明", true),
        ("payments-api2 restarted", "payments-api", false),
    ] {
        let from = text.find(name).unwrap();
        assert_eq!(
            stands_as_words(text, from, from + name.len()),
            whole,
            "{name} in {text}"
        );
    }
}
