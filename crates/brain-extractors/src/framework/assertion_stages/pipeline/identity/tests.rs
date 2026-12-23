use brain_core::nodes::assertion_derivation::{
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, SchemaViewLimits,
};
use serde_json::{json, Value};

use super::*;
use crate::framework::item::composition;

/// The system schema's referent labels, in their declared order.
const KINDS: [&str; 4] = ["person", "organization", "place", "thing"];

fn schema() -> AssertionSchema {
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::new([DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: KINDS
                .iter()
                .zip(0u16..)
                .map(|(key, id)| DetectionLabel {
                    id: DetectionLabelId(id),
                    key: (*key).into(),
                    prompt: format!("named {key}").into(),
                    entity_type: None,
                })
                .collect(),
        }]),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 1024,
        },
    )
    .unwrap()
}

/// One composed fact quoting `quote`, with `roles` and an optional property.
fn fact(quote: &str, base_form: &str, roles: Value, property: Option<&str>) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": base_form, "definition": "fixture sense", "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single",
        "property": property.map(|name| json!({"name": name, "values": "one", "known": null})),
        "basis": "stated", "links": [], "value_time": null,
        "source": {"who": "unknown creator", "relayed_by": null},
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    })
}

/// A role quoting `quote` whose referent the composer names `name`.
fn role(role: &str, quote: &str, name: &str) -> Value {
    json!({"role": role, "quote": quote, "name": name, "kind": ""})
}

/// A detection of the `nth` occurrence of `surface` under the label `kind`.
struct Detected {
    surface: &'static str,
    nth: usize,
    kind: &'static str,
    score: f32,
}

const fn detected(surface: &'static str, nth: usize, kind: &'static str, score: f32) -> Detected {
    Detected {
        surface,
        nth,
        kind,
        score,
    }
}

/// One entity slot after grounding: the words it cites, the name it
/// resolves by, the referent label it carries and the identity rule that
/// bound its words, when one did.
#[derive(Debug, PartialEq, Eq, Hash, Clone)]
struct Slot {
    cited: String,
    name: String,
    kind: Option<&'static str>,
    rule: Option<IdentityRule>,
}

/// Composes `facts` and `names` over `text`, grounds them against
/// `detections`, and returns every entity slot of every fact.
fn ground(text: &str, detections: &[Detected], facts: Vec<Value>, names: Value) -> Vec<Slot> {
    ground_in(
        text,
        None,
        brain_core::nodes::PrecedingTurns::none(),
        detections,
        facts,
        names,
    )
}

/// [`ground`] for a memory whose source context is `source` and whose
/// session offered `preceding` before it.
fn ground_in(
    text: &str,
    source: Option<&SourceContext>,
    preceding: &brain_core::nodes::PrecedingTurns,
    detections: &[Detected],
    facts: Vec<Value>,
    names: Value,
) -> Vec<Slot> {
    ground_all(text, source, preceding, detections, facts, names).0
}

/// The words of every `referent` qualifier grounding keeps as a mention of
/// the memory rather than a referent.
fn ground_mentions(
    text: &str,
    detections: &[Detected],
    facts: Vec<Value>,
    names: Value,
) -> Vec<String> {
    ground_all(
        text,
        None,
        brain_core::nodes::PrecedingTurns::none(),
        detections,
        facts,
        names,
    )
    .1
}

/// Every entity slot of every fact after grounding, and the words of every
/// `referent` qualifier kept as a mention.
fn ground_all(
    text: &str,
    source: Option<&SourceContext>,
    preceding: &brain_core::nodes::PrecedingTurns,
    detections: &[Detected],
    facts: Vec<Value>,
    names: Value,
) -> (Vec<Slot>, Vec<String>) {
    let schema = schema();
    let deadline = Instant::now() + Duration::from_secs(30);
    let label =
        |kind: &str| DetectionLabelId(KINDS.iter().position(|key| *key == kind).unwrap() as u16);
    let findings = DetectInput {
        memory_id: MemoryId::NULL,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 8,
        },
    }
    .complete(
        detections
            .iter()
            .map(|found| {
                let (start, _) = text.match_indices(found.surface).nth(found.nth).unwrap();
                DetectedMatch {
                    label: label(found.kind),
                    span: Span::new(start as u32, (start + found.surface.len()) as u32).unwrap(),
                    score: found.score,
                }
            })
            .collect(),
    )
    .unwrap();
    let input = ComposeInput::new(
        text,
        MemoryOrigin {
            source,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            preceding,
        },
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 16384,
            candidates: ComposeLimits {
                max_candidates: 16,
                max_roles: 32,
            },
        },
    )
    .unwrap();
    let composed = composition::decode(
        input,
        &json!({"assertions": facts, "names": names}).to_string(),
    )
    .unwrap()
    .into_value();
    let mut names = composed.names().to_vec();
    names.sort_unstable_by_key(|name| (name.span.start(), name.span.end(), name.label));
    let mut rows = composed.into_candidates().into_vec();
    ground::bind(
        &input,
        findings.value(),
        &names,
        &ground::Deixis::new(input.memory_text(), Vec::new()),
        &mut rows,
        32,
    );
    let kind_of = |label: Option<DetectionLabelId>| label.map(|label| KINDS[label.0 as usize]);
    let mut slots = Vec::new();
    let mut mentions = Vec::new();
    for row in &rows {
        let CandidateOutcome::Decoded(candidate) = &row.outcome else {
            panic!("{text}: {row:?}");
        };
        for field in candidate.fields() {
            if let CandidateRole::Qualifier {
                label,
                value: CandidateSlot::Literal { text: words, .. },
            } = field
            {
                if &**label == ground::EMBEDDED_REFERENT {
                    mentions.push(words.to_string());
                }
                continue;
            }
            let CandidateSlot::Entity(entity) = field.value() else {
                continue;
            };
            let (span, name, label) = match entity.reference {
                CandidateEntityRef::Finding(id) => {
                    let hit = findings.value().get(id).unwrap();
                    (hit.span, None, Some(hit.label))
                }
                CandidateEntityRef::Named(named) => {
                    (named.span, entity.resolved_name(), named.label)
                }
                CandidateEntityRef::Source(_) => continue,
            };
            let cited = span.slice(text).unwrap().to_owned();
            slots.push(Slot {
                name: name.map_or_else(|| cited.clone(), Into::into),
                cited,
                kind: kind_of(label),
                rule: entity.identity_rule(),
            });
        }
    }
    mentions.sort_unstable();
    (slots, mentions)
}

/// The distinct names and kinds the slots citing words of `referent` carry.
fn identities(slots: &[Slot], cites: impl Fn(&str) -> bool) -> Vec<(String, Option<&'static str>)> {
    let mut identities: Vec<_> = slots
        .iter()
        .filter(|slot| cites(&slot.cited))
        .map(|slot| (slot.name.clone(), slot.kind))
        .collect();
    identities.sort_unstable();
    identities.dedup();
    identities
}

#[test]
fn a_name_written_with_and_without_its_type_word_is_one_referent_named_without_it() {
    // Sensor reading, service log and legal filing: the detector spans the
    // type word, the composer names the referent without it.
    let cases = [
        (
            "Sensor T-12 in warehouse B read 37.5 C. T-12 was recalibrated on Friday.",
            vec![
                detected("Sensor T-12", 0, "thing", 0.861),
                detected("warehouse B", 0, "place", 0.995),
                detected("T-12", 1, "thing", 0.9),
            ],
            vec![
                fact(
                    "Sensor T-12 in warehouse B read 37.5 C",
                    "read",
                    json!([role("subject", "Sensor T-12", "T-12")]),
                    None,
                ),
                fact(
                    "T-12 was recalibrated",
                    "recalibrate",
                    json!([role("subject", "T-12", "T-12")]),
                    None,
                ),
            ],
            "T-12",
            "thing",
        ),
        (
            "service auth-gateway restarted at 03:12; auth-gateway is healthy again.",
            vec![detected("service auth-gateway", 0, "thing", 0.8)],
            vec![
                fact(
                    "service auth-gateway restarted",
                    "restart",
                    json!([role("subject", "service auth-gateway", "auth-gateway")]),
                    None,
                ),
                fact(
                    "auth-gateway is healthy again",
                    "be healthy",
                    json!([role("subject", "auth-gateway", "auth-gateway")]),
                    None,
                ),
            ],
            "auth-gateway",
            "thing",
        ),
        (
            "Defendant Northwind Holdings filed a motion; Northwind Holdings later withdrew it.",
            vec![detected(
                "Defendant Northwind Holdings",
                0,
                "organization",
                0.8,
            )],
            vec![
                fact(
                    "Defendant Northwind Holdings filed a motion",
                    "file",
                    json!([role(
                        "subject",
                        "Defendant Northwind Holdings",
                        "Northwind Holdings"
                    )]),
                    None,
                ),
                fact(
                    "Northwind Holdings later withdrew it",
                    "withdraw",
                    json!([role("subject", "Northwind Holdings", "Northwind Holdings")]),
                    None,
                ),
            ],
            "Northwind Holdings",
            "organization",
        ),
    ];
    for (text, detections, facts, name, kind) in cases {
        let slots = ground(text, &detections, facts, json!([]));
        assert_eq!(
            identities(&slots, |cited| cited.contains(name)),
            [(name.to_owned(), Some(kind))],
            "{text}: {slots:#?}"
        );
        assert!(
            slots
                .iter()
                .filter(|slot| slot.cited.contains(name))
                .count()
                >= 3,
            "{text}: every spelling stays cited: {slots:#?}"
        );
    }
    // The other detected span of the sensor reading, which no role cites,
    // stays a mention of the memory.
    let text = "Sensor T-12 in warehouse B read 37.5 C.";
    let detections = [
        detected("Sensor T-12", 0, "thing", 0.861),
        detected("warehouse B", 0, "place", 0.995),
    ];
    let facts = || {
        vec![fact(
            "Sensor T-12 in warehouse B read 37.5 C",
            "read",
            json!([role("subject", "Sensor T-12", "T-12")]),
            None,
        )]
    };
    let slots = ground(text, &detections, facts(), json!([]));
    assert!(identities(&slots, |cited| cited == "warehouse B").is_empty());
    assert_eq!(
        ground_mentions(text, &detections, facts(), json!([])),
        ["warehouse B"]
    );
}

#[test]
fn a_title_and_a_name_are_one_person() {
    // Clinical note and chat: a title before the name the composer gives.
    for (text, first, title, name, later) in [
        (
            "Dr. Imani reviewed the scan. Imani ordered an MRI.",
            "Dr. Imani reviewed the scan",
            "Dr. Imani",
            "Imani",
            "Imani ordered an MRI",
        ),
        (
            "Coach Rivera moved practice to 6. Rivera will bring the cones.",
            "Coach Rivera moved practice to 6",
            "Coach Rivera",
            "Rivera",
            "Rivera will bring the cones",
        ),
    ] {
        let slots = ground(
            text,
            &[
                detected(title, 0, "person", 0.95),
                detected(name, 1, "person", 0.97),
            ],
            vec![
                fact(first, "act", json!([role("subject", title, name)]), None),
                fact(later, "act", json!([role("subject", name, name)]), None),
            ],
            json!([]),
        );
        assert_eq!(
            identities(&slots, |cited| cited.contains(name)),
            [(name.to_owned(), Some("person"))],
            "{text}: {slots:#?}"
        );
    }
}

#[test]
fn a_referent_a_fact_names_takes_that_proper_name_over_its_description() {
    // A business and a pet: the composer resolves the description and the
    // name it is given to one referent it names by the description.
    let bakery =
        "Leah's bakery in Denver is called Rise and Crumb; she works there with her friend Tom.";
    let bakery_facts = || {
        vec![
            fact(
                "Leah's bakery in Denver is called Rise and Crumb",
                "call",
                json!([
                    role("subject", "Leah's bakery in Denver", "bakery"),
                    role("object", "Rise and Crumb", "bakery"),
                ]),
                Some("name"),
            ),
            fact(
                "she works there with her friend Tom",
                "work",
                json!([
                    role("subject", "she", "Leah"),
                    role("object", "there", "bakery")
                ]),
                None,
            ),
        ]
    };
    let bakery_detections = [
        detected("Leah", 0, "person", 0.937),
        detected("Denver", 0, "place", 0.99),
        detected("Tom", 0, "person", 0.98),
    ];
    let bakery_slot =
        |cited: &str| ["Leah's bakery in Denver", "Rise and Crumb", "there"].contains(&cited);
    let slots = ground(
        bakery,
        &bakery_detections,
        bakery_facts(),
        json!([{"name": "Rise and Crumb", "kind": "organization"}]),
    );
    assert_eq!(
        identities(&slots, bakery_slot),
        [("Rise and Crumb".to_owned(), Some("organization"))],
        "{slots:#?}"
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Leah" || cited == "she"),
        [("Leah".to_owned(), Some("person"))],
        "{slots:#?}"
    );
    // Without a listed kind the name still wins; no evidence gives no kind.
    let slots = ground(bakery, &bakery_detections, bakery_facts(), json!([]));
    assert_eq!(
        identities(&slots, bakery_slot),
        [("Rise and Crumb".to_owned(), None)],
        "{slots:#?}"
    );

    let pet = "Our new cat is named Miso; the cat sleeps all day.";
    let slots = ground(
        pet,
        &[],
        vec![
            fact(
                "Our new cat is named Miso",
                "name",
                json!([
                    role("subject", "Our new cat", "cat"),
                    role("object", "Miso", "cat"),
                ]),
                Some("name"),
            ),
            fact(
                "the cat sleeps all day",
                "sleep",
                json!([role("subject", "the cat", "cat")]),
                None,
            ),
        ],
        json!([{"name": "Miso", "kind": "thing"}]),
    );
    assert_eq!(
        identities(&slots, |_| true),
        [("Miso".to_owned(), Some("thing"))],
        "{slots:#?}"
    );
}

#[test]
fn the_composers_kind_for_a_name_outranks_the_detector_label() {
    // A service in an incident ticket and a meeting in a chat, each labelled
    // an organization by the detector and listed as a thing by the composer.
    for (text, quote, name, score) in [
        (
            "INC-2041: payments-api returned 502 errors.",
            "payments-api",
            "payments-api",
            0.855,
        ),
        (
            "Our team standup is at 9:30.",
            "Our team standup",
            "team standup",
            0.785,
        ),
    ] {
        let slots = ground(
            text,
            &[detected(name, 0, "organization", score)],
            vec![fact(
                text.trim_end_matches('.'),
                "be",
                json!([role("subject", quote, name)]),
                None,
            )],
            json!([{"name": name, "kind": "thing"}]),
        );
        assert_eq!(
            identities(&slots, |cited| cited.contains(name)),
            [(name.to_owned(), Some("thing"))],
            "{text}: {slots:#?}"
        );
    }
    // With no listed kind the detector label stands.
    let text = "Acme Corp agreed to renew the contract.";
    let slots = ground(
        text,
        &[detected("Acme Corp", 0, "organization", 0.98)],
        vec![fact(
            "Acme Corp agreed to renew the contract",
            "agree",
            json!([role("subject", "Acme Corp", "Acme Corp")]),
            None,
        )],
        json!([]),
    );
    assert_eq!(
        identities(&slots, |_| true),
        [("Acme Corp".to_owned(), Some("organization"))]
    );
}

#[test]
fn a_longer_name_holding_another_referent_stays_a_referent_of_its_own() {
    // "Acme" names a second referent inside the detected span, so "flight 12"
    // is not that span without a classifier.
    let text = "Acme flight 12 landed at noon.";
    let slots = ground(
        text,
        &[detected("Acme flight 12", 0, "thing", 0.9)],
        vec![fact(
            "Acme flight 12 landed",
            "land",
            json!([role("subject", "Acme flight 12", "flight 12")]),
            None,
        )],
        json!([{"name": "Acme", "kind": "organization"}]),
    );
    let mut names: Vec<_> = slots.iter().map(|slot| slot.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["Acme", "Acme flight 12", "flight 12"], "{slots:#?}");
}

/// A role quoting `quote` whose referent the composer names `name` and
/// classifies as `kind`.
fn kinded(role: &str, quote: &str, name: &str, kind: &str) -> Value {
    json!({"role": role, "quote": quote, "name": name, "kind": kind})
}

#[test]
fn a_described_referent_with_no_kind_from_the_composer_or_detector_has_none_in_each_domain() {
    // Contract, deployment log and retail note: the composer names an event, a
    // change or an abstract noun but gives it no kind, and the detector spans
    // nothing there. A described individual the detector spans keeps its kind.
    let cases = [
        (
            "Acme Corp later reduced the renewal to $45,000 per year.",
            vec![detected("Acme Corp", 0, "organization", 0.98)],
            ("the renewal", "renewal"),
            kinded("object", "the renewal", "renewal", ""),
        ),
        (
            "Priya rolled back the 10:05 deploy.",
            vec![detected("Priya", 0, "person", 0.99)],
            ("the 10:05 deploy", "deploy"),
            kinded("object", "the 10:05 deploy", "deploy", ""),
        ),
        (
            "Maria Chen negotiated a discount.",
            vec![detected("Maria Chen", 0, "person", 1.0)],
            ("a discount", "discount"),
            role("object", "a discount", "discount"),
        ),
    ];
    for (text, detections, (_, name), object) in cases {
        let subject_quote = detections[0].surface;
        let facts = vec![fact(
            text.trim_end_matches('.'),
            "change",
            json!([role("subject", subject_quote, subject_quote), object]),
            None,
        )];
        let slots = ground(text, &detections, facts, json!([]));
        assert_eq!(
            identities(&slots, |cited| cited.contains(name)),
            [(name.to_owned(), None)],
            "{text}"
        );
        assert_eq!(
            identities(&slots, |cited| cited == subject_quote)
                .into_iter()
                .map(|(_, kind)| kind.is_some())
                .collect::<Vec<_>>(),
            [true],
            "{text}"
        );
    }
}

#[test]
fn the_composers_kind_for_a_described_referent_outranks_the_detector_label_in_each_domain() {
    // Chat, hospital roster and lab schedule: the detector labels a recurring
    // occasion an organization; the composer, reading the whole memory,
    // classifies it as a thing. Without a composer kind the detector's stands.
    let cases = [
        (
            "Our team standup is at 9:30.",
            "Our team standup",
            "team standup",
        ),
        (
            "The night shift starts at 22:00.",
            "The night shift",
            "night shift",
        ),
        (
            "The weekly assay run moved to Friday.",
            "The weekly assay run",
            "weekly assay run",
        ),
    ];
    for (text, quote, name) in cases {
        let detections = [detected(name, 0, "organization", 0.78)];
        let classified = ground(
            text,
            &detections,
            vec![fact(
                text.trim_end_matches('.'),
                "be at",
                json!([kinded("subject", quote, name, "thing")]),
                Some("start time"),
            )],
            json!([]),
        );
        assert_eq!(
            identities(&classified, |cited| cited.contains(name)),
            [(name.to_owned(), Some("thing"))],
            "{text}"
        );
        let unclassified = ground(
            text,
            &detections,
            vec![fact(
                text.trim_end_matches('.'),
                "be at",
                json!([role("subject", quote, name)]),
                Some("start time"),
            )],
            json!([]),
        );
        assert_eq!(
            identities(&unclassified, |cited| cited.contains(name)),
            [(name.to_owned(), Some("organization"))],
            "{text}"
        );
    }
}

/// Live shape: the composer quotes only the code ("T-12") inside the longer
/// name the detector found ("Sensor T-12"). Equipment, aviation and pharmacy:
/// the code and the longer name are one referent, not a role plus a separate
/// referent qualifier. Words that are not a code never bind to a longer name
/// around them ("Leah" inside "Leah's bakery").
#[test]
fn a_code_quoted_inside_a_longer_detected_name_is_that_referent() {
    let cases = [
        (
            "Sensor T-12 in warehouse B read 37.5 C.",
            "Sensor T-12",
            "T-12",
            "read",
            "thing",
        ),
        (
            "Flight UA-917 to Denver landed late.",
            "Flight UA-917",
            "UA-917",
            "landed",
            "thing",
        ),
        (
            "Lot B12-7 of amlodipine passed release.",
            "Lot B12-7",
            "B12-7",
            "passed",
            "thing",
        ),
    ];
    for (text, longer, code, verb, kind) in cases {
        let quote = &text[..text.find(verb).unwrap() + verb.len()];
        let slots = ground(
            text,
            &[detected(longer, 0, kind, 0.86)],
            vec![fact(
                quote,
                verb,
                json!([role("subject", code, code)]),
                None,
            )],
            json!([]),
        );
        assert_eq!(
            identities(&slots, |cited| cited.contains(code)),
            vec![(longer.to_owned(), Some(kind))],
            "{text}: {slots:?}"
        );
    }

    let text = "Leah's bakery opened downtown.";
    let slots = ground(
        text,
        &[detected("Leah's bakery", 0, "organization", 0.9)],
        vec![fact(
            "Leah's bakery opened",
            "open",
            json!([role("subject", "Leah", "Leah")]),
            None,
        )],
        json!([]),
    );
    assert!(
        slots.iter().any(|slot| slot.name == "Leah"),
        "a name that is no code stays its own referent: {slots:?}"
    );
}

/// The kinds the slots citing exactly `cited` carry.
fn kinds_of(slots: &[Slot], cited: &str) -> Vec<Option<&'static str>> {
    let mut kinds: Vec<_> = slots
        .iter()
        .filter(|slot| slot.cited == cited)
        .map(|slot| slot.kind)
        .collect();
    kinds.dedup();
    kinds
}

#[test]
fn a_common_noun_the_composer_describes_carries_no_kind() {
    // Legal, clinical and household notes: the composer names a definite or
    // indefinite description by its bare common noun. Nothing in the memory
    // marks that noun as a name, so it carries no kind and creates no entity.
    let cases = [
        (
            "Acme Corp signed the contract on Monday.",
            kinded("object", "the contract", "contract", "thing"),
            "the contract",
        ),
        (
            "Dr. Imani ordered the MRI for Thursday.",
            kinded("object", "the MRI", "MRI", "thing"),
            "the MRI",
        ),
        (
            "Ana borrowed a ladder from her neighbour.",
            kinded("object", "a ladder", "ladder", "thing"),
            "a ladder",
        ),
    ];
    for (text, object, cited) in cases {
        let quote = text.trim_end_matches('.');
        let slots = ground(
            text,
            &[],
            vec![fact(quote, "act", json!([object]), None)],
            json!([]),
        );
        assert_eq!(kinds_of(&slots, cited), [None], "{text}: {slots:#?}");
    }
}

#[test]
fn a_bare_numbered_cased_or_personal_referent_keeps_its_kind() {
    // Pharmacy, logistics, code review and lease notes.
    let cases = [
        (
            "The nurse gave amlodipine at noon.",
            kinded("object", "amlodipine", "amlodipine", "thing"),
            "amlodipine",
            Some("thing"),
        ),
        (
            "Pallets wait in the warehouse C bay.",
            kinded("location", "the warehouse C", "warehouse C", "place"),
            "the warehouse C",
            Some("place"),
        ),
        (
            "Lena merged the PR #4471 today.",
            kinded("object", "the PR #4471", "PR #4471", "thing"),
            "the PR #4471",
            Some("thing"),
        ),
        (
            "Rent is due and the tenant paid it.",
            kinded("subject", "the tenant", "tenant", "person"),
            "the tenant",
            Some("person"),
        ),
        (
            "Our weekly ops review moved to Friday.",
            kinded(
                "subject",
                "Our weekly ops review",
                "weekly ops review",
                "thing",
            ),
            "Our weekly ops review",
            Some("thing"),
        ),
    ];
    for (text, role, cited, kind) in cases {
        let quote = text.trim_end_matches('.');
        let slots = ground(
            text,
            &[],
            vec![fact(quote, "act", json!([role]), None)],
            json!([]),
        );
        assert_eq!(kinds_of(&slots, cited), [kind], "{text}: {slots:#?}");
    }
}

#[test]
fn a_detected_head_of_a_description_left_unnamed_carries_no_kind() {
    // Release note: the composer keeps "The deploy freeze" a literal; the
    // detector spans its head noun. Without name evidence the head carries no
    // kind. A cased head ("the Atlas rollout") keeps the detector's kind.
    let slots = ground(
        "The deploy freeze starts on Friday.",
        &[detected("deploy freeze", 0, "thing", 0.8)],
        vec![fact(
            "The deploy freeze starts on Friday",
            "start",
            json!([{"role": "subject", "quote": "The deploy freeze"}]),
            None,
        )],
        json!([]),
    );
    assert_eq!(kinds_of(&slots, "deploy freeze"), [None], "{slots:#?}");
    let slots = ground(
        "We paused the Atlas rollout yesterday.",
        &[detected("Atlas rollout", 0, "thing", 0.8)],
        vec![fact(
            "We paused the Atlas rollout",
            "pause",
            json!([{"role": "object", "quote": "the Atlas rollout"}]),
            None,
        )],
        json!([]),
    );
    assert_eq!(
        kinds_of(&slots, "Atlas rollout"),
        [Some("thing")],
        "{slots:#?}"
    );
}

#[test]
fn an_identifier_no_fact_cites_is_a_mention_of_the_memory() {
    // Ops ticket header, order note and flight change: the composer cites the
    // service, the customer and the gate, never the code.
    let cases = [
        (
            "INC-2041: payments-api returned 502 after the 10:05 deploy.",
            fact(
                "payments-api returned 502",
                "return",
                json!([role("subject", "payments-api", "payments-api")]),
                None,
            ),
            "INC-2041",
        ),
        (
            "Order SO-5531 shipped late, Priya said.",
            fact(
                "Priya said",
                "say",
                json!([role("subject", "Priya", "Priya")]),
                None,
            ),
            "SO-5531",
        ),
        (
            "Gate B22 changed again; UA917 now boards at noon.",
            fact(
                "Gate B22 changed again",
                "change",
                json!([role("subject", "Gate B22", "Gate B22")]),
                None,
            ),
            "UA917",
        ),
    ];
    for (text, composed, code) in cases {
        let slots = ground(text, &[], vec![composed], json!([]));
        assert_eq!(
            kinds_of(&slots, code),
            [Some("thing")],
            "{text}: {slots:#?}"
        );
        for value in ["502", "10:05", "05", "10"] {
            assert!(kinds_of(&slots, value).is_empty(), "{text}: {slots:#?}");
        }
    }
}

#[test]
fn a_number_with_a_unit_or_a_measured_property_name_is_no_identifier() {
    // Clinical reading, media spec, schedule and model size: each mixes
    // letters and digits but is a value or the name of what is measured.
    let cases = [
        (
            "The patient's SpO2 was 91% this morning.",
            fact(
                "The patient's SpO2 was 91%",
                "be",
                json!([role("subject", "The patient", "patient"), {"role": "object", "quote": "91%"}]),
                Some("oxygen saturation"),
            ),
            "SpO2",
        ),
        (
            "Ravi bought a 4K monitor.",
            fact(
                "Ravi bought a 4K monitor",
                "buy",
                json!([role("subject", "Ravi", "Ravi"), {"role": "object", "quote": "a 4K monitor"}]),
                None,
            ),
            "4K",
        ),
        (
            "Standup moved to 10am, Lena wrote.",
            fact(
                "Lena wrote",
                "write",
                json!([role("subject", "Lena", "Lena")]),
                None,
            ),
            "10am",
        ),
        (
            "The 3B model beat the baseline, Ivo said.",
            fact(
                "Ivo said",
                "say",
                json!([role("subject", "Ivo", "Ivo")]),
                None,
            ),
            "3B",
        ),
    ];
    for (text, composed, word) in cases {
        let slots = ground(text, &[], vec![composed], json!([]));
        assert!(kinds_of(&slots, word).is_empty(), "{text}: {slots:#?}");
    }
}

#[test]
fn a_code_cited_as_a_value_is_a_mention_while_a_unit_shaped_value_stays_a_quantity() {
    // Parcel, vehicle and hotel records: the composer cites each code as the
    // value of a property fact. A code mixing letters and digits after its
    // leading number is no amount, so the identifier floor makes it a mention.
    // A room "3B" has the shape of a number with a unit ("3B" parameters, "85C"):
    // it stays a quantity and is no identifier.
    let codes = [
        (
            "The parcel's tracking number is 1Z999AA10123456784.",
            "The parcel's tracking number is 1Z999AA10123456784",
            "The parcel",
            "parcel",
            "1Z999AA10123456784",
        ),
        (
            "The van's VIN is 1HGCM82633A004352.",
            "The van's VIN is 1HGCM82633A004352",
            "The van",
            "van",
            "1HGCM82633A004352",
        ),
    ];
    for (text, quote, holder, name, code) in codes {
        let slots = ground(
            text,
            &[],
            vec![fact(
                quote,
                "be",
                json!([role("subject", holder, name), {"role": "object", "quote": code}]),
                Some("identifier"),
            )],
            json!([]),
        );
        assert_eq!(
            kinds_of(&slots, code),
            [Some("thing")],
            "{text}: {slots:#?}"
        );
    }
    let text = "Mira's hotel room is 3B.";
    let slots = ground(
        text,
        &[],
        vec![fact(
            "Mira's hotel room is 3B",
            "be",
            json!([role("subject", "Mira", "Mira"), {"role": "object", "quote": "3B"}]),
            Some("room"),
        )],
        json!([]),
    );
    assert!(kinds_of(&slots, "3B").is_empty(), "{text}: {slots:#?}");
}

#[test]
fn a_name_labelled_a_person_and_a_thing_in_one_memory_is_one_referent() {
    // A pet-sitter's note and a lab log: the model labels one name a person
    // in one role and a thing in another. One spelling is one referent; the
    // kind the composer listed for the name decides.
    let cases = [
        (
            "Rufo chewed the charger, so I walked Rufo early.",
            "Rufo chewed the charger, so I walked Rufo",
            "Rufo",
        ),
        (
            "Kestrel failed calibration, then the team rebooted Kestrel.",
            "Kestrel failed calibration, then the team rebooted Kestrel",
            "Kestrel",
        ),
    ];
    for (text, quote, name) in cases {
        let facts = vec![fact(
            quote,
            "act",
            json!([
                {"role": "subject", "quote": name, "name": name, "kind": "person"},
                {"role": "object", "quote": name, "name": name, "kind": "thing"}
            ]),
            None,
        )];
        let slots = ground(
            text,
            &[
                detected(name, 0, "person", 0.9),
                detected(name, 1, "thing", 0.8),
            ],
            facts,
            json!([{"name": name, "kind": "thing"}]),
        );
        assert_eq!(
            identities(&slots, |cited| cited == name),
            vec![(name.to_owned(), Some("thing"))],
            "{text}: {slots:?}"
        );
    }
}

#[test]
fn a_spelling_the_roles_give_one_kind_stays_one_referent() {
    // Chat: the detector labels the second span a place, but no role gives
    // the name another kind, so both spans are the one person.
    let text = "Jordan called Sam, and later Jordan wrote back.";
    let facts = vec![
        fact(
            "Jordan called Sam",
            "call",
            json!([
                {"role": "subject", "quote": "Jordan", "name": "Jordan", "kind": "person"},
                {"role": "object", "quote": "Sam", "name": "Sam", "kind": "person"}
            ]),
            None,
        ),
        fact(
            "later Jordan wrote back",
            "write",
            json!([{"role": "subject", "quote": "Jordan", "name": "Jordan", "kind": "person"}]),
            None,
        ),
    ];
    let slots = ground(
        text,
        &[
            detected("Jordan", 0, "person", 0.9),
            detected("Jordan", 1, "place", 0.6),
        ],
        facts,
        json!([{"name": "Jordan", "kind": "person"}, {"name": "Sam", "kind": "person"}]),
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Jordan"),
        vec![("Jordan".to_owned(), Some("person"))],
        "{slots:?}"
    );
}

#[test]
fn a_detected_name_the_composer_names_as_another_referent_is_that_referents_spelling() {
    // Sports club roster: the nickname is detected and listed, and the
    // composer names the quoted nickname by the person's full name.
    let text = "Robert Mensah, whom everyone calls Bobby, coaches the swim team.";
    let facts = vec![
        fact(
            "whom everyone calls Bobby",
            "call",
            json!([
                {"role": "object", "quote": "Bobby", "name": "Robert Mensah", "kind": "person"}
            ]),
            None,
        ),
        fact(
            "Robert Mensah, whom everyone calls Bobby, coaches the swim team",
            "coach",
            json!([
                {"role": "subject", "quote": "Robert Mensah", "name": "Robert Mensah", "kind": "person"}
            ]),
            None,
        ),
    ];
    let slots = ground(
        text,
        &[
            detected("Robert Mensah", 0, "person", 0.99),
            detected("Bobby", 0, "person", 0.88),
        ],
        facts,
        json!([{"name": "Robert Mensah", "kind": "person"}, {"name": "Bobby", "kind": "person"}]),
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Bobby" || cited == "Robert Mensah"),
        vec![("Robert Mensah".to_owned(), Some("person"))],
        "{slots:?}"
    );
}

#[test]
fn a_listed_short_name_a_role_names_by_a_fuller_name_is_that_one_referent() {
    // Club calendar, as composed live: the memory writes only the first
    // names, the composer lists them and names each quoted first name by the
    // person's full name.
    let text = "Priya and Tomasz have a book club call every first Monday of the month.";
    let facts = vec![fact(
        "Priya and Tomasz have a book club call every first Monday of the month",
        "have",
        json!([
            {"role": "subject", "quote": "Priya", "name": "Priya Raman", "kind": "person"},
            {"role": "participant", "quote": "Tomasz", "name": "Tomasz Novak", "kind": "person"}
        ]),
        None,
    )];
    let slots = ground(
        text,
        &[
            detected("Priya", 0, "person", 0.95),
            detected("Tomasz", 0, "person", 0.93),
        ],
        facts,
        json!([{"name": "Priya", "kind": "person"}, {"name": "Tomasz", "kind": "person"}]),
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Priya"),
        vec![("Priya Raman".to_owned(), Some("person"))],
        "{slots:?}"
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Tomasz"),
        vec![("Tomasz Novak".to_owned(), Some("person"))],
        "{slots:?}"
    );
}

#[test]
fn every_occurrence_of_a_short_name_the_roles_name_one_way_is_that_referent() {
    // Facilities log: one fact gives the short name a role named by the full
    // name; another only mentions it, so grounding keeps it as a referent of
    // that fact.
    let text = "Priya booked the boardroom. Priya and Tomasz host the review.";
    let facts = vec![
        fact(
            "Priya booked the boardroom",
            "book",
            json!([
                {"role": "subject", "quote": "Priya", "name": "Priya Raman", "kind": "person"},
                {"role": "object", "quote": "the boardroom", "name": "boardroom", "kind": "place"}
            ]),
            None,
        ),
        fact(
            "Priya and Tomasz host the review",
            "host",
            json!([{"role": "subject", "quote": "Tomasz", "name": "Tomasz", "kind": "person"}]),
            None,
        ),
    ];
    let slots = ground(
        text,
        &[],
        facts,
        json!([{"name": "Priya", "kind": "person"}, {"name": "Tomasz", "kind": "person"}]),
    );
    assert_eq!(
        slots.iter().filter(|slot| slot.cited == "Priya").count(),
        2,
        "the mention in the second fact is a referent of that fact: {slots:?}"
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Priya"),
        vec![("Priya Raman".to_owned(), Some("person"))],
        "{slots:?}"
    );
}

#[test]
fn a_short_name_the_roles_name_as_two_people_joins_neither() {
    // Office notes: two people share a first name, and each role quoting the
    // first name is named by a different full name.
    let text = "Maria Chen and Maria Lopez share an office. Maria waters the plants and Maria orders lunch.";
    let facts = vec![
        fact(
            "Maria Chen and Maria Lopez share an office",
            "share",
            json!([
                {"role": "subject", "quote": "Maria Chen", "name": "Maria Chen", "kind": "person"},
                {"role": "participant", "quote": "Maria Lopez", "name": "Maria Lopez", "kind": "person"}
            ]),
            None,
        ),
        fact(
            "Maria waters the plants",
            "water",
            json!([{"role": "subject", "quote": "Maria", "name": "Maria Chen", "kind": "person"}]),
            None,
        ),
        fact(
            "Maria orders lunch",
            "order",
            json!([{"role": "subject", "quote": "Maria", "name": "Maria Lopez", "kind": "person"}]),
            None,
        ),
    ];
    let slots = ground(
        text,
        &[],
        facts,
        json!([
            {"name": "Maria Chen", "kind": "person"},
            {"name": "Maria Lopez", "kind": "person"},
            {"name": "Maria", "kind": "person"}
        ]),
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Maria Chen"),
        vec![("Maria Chen".to_owned(), Some("person"))],
        "{slots:?}"
    );
    assert_eq!(
        identities(&slots, |cited| cited == "Maria Lopez"),
        vec![("Maria Lopez".to_owned(), Some("person"))],
        "{slots:?}"
    );
    let named: Vec<_> = slots
        .iter()
        .filter(|slot| slot.cited == "Maria" && slot.name != "Maria")
        .map(|slot| slot.name.as_str())
        .collect();
    assert_eq!(named, vec!["Maria Chen", "Maria Lopez"], "{slots:?}");
}

/// A memory, its detections, the role composed over it, the words the role
/// cites and the kind the slot keeps.
type PersonCase = (
    &'static str,
    Vec<Detected>,
    Value,
    &'static str,
    Option<&'static str>,
);

#[test]
fn a_person_kind_stands_only_for_a_name_the_writing_grounds() {
    // Live LoCoMo shapes: the detector labels a sentence-initial pronoun and
    // group nouns `person`, and a composer names them so. Real names keep
    // the kind: written as a name mid-sentence, only ever capitalised, a
    // definite description of one individual, or a script without case.
    let cases: [PersonCase; 9] = [
        (
            "They sure look like they do! Adorable!",
            vec![detected("They", 0, "person", 0.76)],
            kinded("subject", "They", "They", "person"),
            "They",
            None,
        ),
        (
            "Writing and hanging with friends! I have a good time with people.",
            vec![
                detected("friends", 0, "person", 0.83),
                detected("people", 0, "person", 0.77),
            ],
            kinded("participant", "people", "people", "person"),
            "people",
            None,
        ),
        (
            "he said the bus was late.",
            vec![],
            kinded("subject", "he", "he", "person"),
            "he",
            None,
        ),
        (
            "Hey Nate! Long time no see!",
            vec![],
            kinded("recipient", "Nate", "Nate", "person"),
            "Nate",
            Some("person"),
        ),
        (
            "Kai hurt his knee on Monday.",
            vec![detected("Kai", 0, "person", 0.9)],
            kinded("subject", "Kai", "Kai", "person"),
            "Kai",
            Some("person"),
        ),
        (
            "Later MK found the key.",
            vec![],
            kinded("subject", "MK", "MK", "person"),
            "MK",
            Some("person"),
        ),
        (
            "Rent is due and the tenant paid it.",
            vec![],
            kinded("subject", "the tenant", "tenant", "person"),
            "the tenant",
            Some("person"),
        ),
        (
            "张伟到了办公室。",
            vec![],
            kinded("subject", "张伟", "张伟", "person"),
            "张伟",
            Some("person"),
        ),
        (
            "talked to sarah about the move.",
            vec![detected("sarah", 0, "person", 0.8)],
            kinded("object", "sarah", "sarah", "person"),
            "sarah",
            None,
        ),
    ];
    for (text, detections, role, cited, kind) in cases {
        let quote = text.trim_end_matches(['.', '!', '。']);
        let slots = ground(
            text,
            &detections,
            vec![fact(quote, "act", json!([role]), None)],
            json!([]),
        );
        assert_eq!(kinds_of(&slots, cited), [kind], "{text}: {slots:#?}");
    }
}

#[test]
fn a_lowercase_name_is_a_person_when_an_earlier_turn_or_the_source_declares_it() {
    // Chat in lowercase: an earlier turn's speaker and a participant the
    // source declares are individuals; a name nothing declares stays words.
    let text = "we watched it with sam, priya and lee.";
    let source = SourceContext::new(
        brain_core::nodes::SourceContextParts {
            created_at: None,
            creator: Some(brain_core::nodes::SourceIdentity::new("nate".into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap()
    .with_utterance(
        brain_core::nodes::Utterance::new(brain_core::nodes::UtteranceParts {
            participants: vec![brain_core::nodes::SourceIdentity::new("priya".into()).unwrap()],
            ..brain_core::nodes::UtteranceParts::default()
        })
        .unwrap(),
    );
    let preceding = brain_core::nodes::PrecedingTurns::new(brain_core::nodes::PrecedingTurn::new(
        Some("sam"),
        "want to watch a movie?",
    ));
    let role = |quote: &str| kinded("participant", quote, quote, "person");
    let slots = ground_in(
        text,
        Some(&source),
        &preceding,
        &[],
        vec![fact(
            text.trim_end_matches('.'),
            "watch",
            json!([role("sam"), role("priya"), role("lee")]),
            None,
        )],
        json!([]),
    );
    assert_eq!(kinds_of(&slots, "sam"), [Some("person")], "{slots:#?}");
    assert_eq!(kinds_of(&slots, "priya"), [Some("person")], "{slots:#?}");
    assert_eq!(kinds_of(&slots, "lee"), [None], "{slots:#?}");
}

#[test]
fn a_description_a_later_reference_points_back_to_is_a_referent() {
    // Chat, release note: a single common noun the composer names a referent
    // by carries a kind once another role refers back to it by other words,
    // even classed by its own noun ("a plan … pitched it"); alone it stays a
    // description without one.
    let text = "The turtles might be small, but both sure have big personalities.";
    let slots = ground(
        text,
        &[],
        vec![
            fact(
                "The turtles might be small",
                "be small",
                json!([kinded("subject", "The turtles", "turtles", "thing")]),
                None,
            ),
            fact(
                "both sure have big personalities",
                "have",
                json!([{"role": "subject", "quote": "both", "name": "turtles", "kind": "thing", "ref": "pro_form"}]),
                None,
            ),
        ],
        json!([]),
    );
    assert_eq!(
        kinds_of(&slots, "The turtles"),
        [Some("thing")],
        "{slots:#?}"
    );

    let text = "I created a plan and pitched it to producers.";
    let slots = ground(
        text,
        &[],
        vec![
            fact(
                "I created a plan",
                "create",
                json!([classed("object", "a plan", "plan", "plan")]),
                None,
            ),
            fact(
                "pitched it to producers",
                "pitch",
                json!([{"role": "object", "quote": "it", "name": "plan", "kind": "thing",
                    "ref": "pro_form", "class": "plan"}]),
                None,
            ),
        ],
        json!([]),
    );
    assert_eq!(kinds_of(&slots, "a plan"), [Some("thing")], "{slots:#?}");

    let text = "The contract was signed on Monday.";
    let slots = ground(
        text,
        &[],
        vec![fact(
            "The contract was signed",
            "sign",
            json!([kinded("subject", "The contract", "contract", "thing")]),
            None,
        )],
        json!([]),
    );
    assert_eq!(kinds_of(&slots, "The contract"), [None], "{slots:#?}");
}

/// A role quoting `quote` whose referent the composer names `name`, kinds a
/// thing and classes as `class`.
fn classed(role: &str, quote: &str, name: &str, class: &str) -> Value {
    json!({"role": role, "quote": quote, "name": name, "kind": "thing", "class": class})
}

#[test]
fn a_lowercase_domain_concept_the_composer_classes_as_itself_is_an_entity() {
    // Lab note, pharmacy, chat: a lowercase concept named and classed by its
    // own word is a referent of its own, whatever the word.
    let cases = [
        (
            "The lab sequenced dna from the sample.",
            classed("object", "dna", "dna", "dna"),
            "dna",
        ),
        (
            "She tolerates metformin well.",
            classed("object", "metformin", "metformin", "metformin"),
            "metformin",
        ),
        (
            "I'm allergic to pets.",
            classed("object", "pets", "pets", "pet"),
            "pets",
        ),
    ];
    for (text, role, cited) in cases {
        let quote = text.trim_end_matches('.');
        let slots = ground(
            text,
            &[],
            vec![fact(quote, "act", json!([role]), None)],
            json!([]),
        );
        assert_eq!(
            kinds_of(&slots, cited),
            [Some("thing")],
            "{text}: {slots:#?}"
        );
    }
}

/// One memory over a concept spelled `{w}`, `{W}` (capitalised) or `{WW}`
/// (upper case): its text, detections as `(surface, nth, kind, score)`,
/// composed facts and listed names, all as templates.
type SpellingFixture = (
    &'static str,
    &'static [(&'static str, usize, &'static str, f32)],
    &'static str,
    &'static str,
);

/// Lab, ward, pharmacy and chat memories that mention one domain concept as
/// a bare referent, a detected span, a held object, a listed name, a
/// sentence-initial word and inside a longer description.
const SPELLING_FIXTURES: [SpellingFixture; 7] = [
    (
        "Maria started lisinopril after the {W} review.",
        &[("{W}", 0, "person", 0.9)],
        r#"[{"id": null, "quote": "Maria started lisinopril after the {W} review", "roles":
            [{"role": "subject", "quote": "Maria", "name": "Maria", "kind": "person"},
             {"role": "object", "quote": "lisinopril", "name": "lisinopril", "kind": "thing"}]}]"#,
        "[]",
    ),
    (
        "The lab sequenced {w} from the sample.",
        &[],
        r#"[{"id": null, "quote": "The lab sequenced {w} from the sample", "roles":
            [{"role": "object", "quote": "{w}", "name": "{w}", "kind": "thing", "class": "{w}"}]}]"#,
        "[]",
    ),
    (
        "She started {w} in March and tolerates {w} well.",
        &[("{w}", 0, "thing", 0.8), ("{w}", 1, "thing", 0.7)],
        r#"[{"id": null, "quote": "She started {w} in March", "roles":
            [{"role": "object", "quote": "{w}", "name": "{w}", "kind": "thing", "class": "medication"}]},
           {"id": null, "quote": "tolerates {w} well", "roles":
            [{"role": "object", "quote": "{w}", "name": "{w}", "kind": "thing", "class": "{w}"}]}]"#,
        "[]",
    ),
    (
        "The patient's {w} was sequenced at the clinic.",
        &[("{w}", 0, "thing", 0.9)],
        r#"[{"id": null, "quote": "The patient's {w} was sequenced", "roles":
            [{"role": "subject", "quote": "The patient's {w}", "name": "{w}", "kind": "thing",
              "ref": "described", "class": "{w}",
              "holder": {"quote": "The patient", "ref": "described", "name": "patient"}}]}]"#,
        "[]",
    ),
    (
        "Dr. Imani prescribed {w} to Priya Shah.",
        &[("Priya Shah", 0, "person", 0.95)],
        r#"[{"id": null, "quote": "Dr. Imani prescribed {w} to Priya Shah", "roles":
            [{"role": "subject", "quote": "Dr. Imani", "name": "Imani", "kind": "person"},
             {"role": "object", "quote": "{w}", "name": "{w}", "kind": "thing"},
             {"role": "recipient", "quote": "Priya Shah", "name": "Priya Shah", "kind": "person"}]}]"#,
        r#"[{"name": "{w}", "kind": "thing"}, {"name": "Priya Shah", "kind": "person"}]"#,
    ),
    (
        "{W} levels rose after the dose.",
        &[],
        r#"[{"id": null, "quote": "{W} levels rose", "roles":
            [{"role": "subject", "quote": "{W} levels", "name": "{w} levels", "kind": "thing"}]}]"#,
        "[]",
    ),
    (
        "The {WW} panel came back and the {w} sample was clean.",
        &[("{WW}", 0, "thing", 0.85)],
        r#"[{"id": null, "quote": "The {WW} panel came back", "roles":
            [{"role": "subject", "quote": "The {WW} panel", "name": "{WW} panel", "kind": "thing"}]},
           {"id": null, "quote": "the {w} sample was clean", "roles":
            [{"role": "subject", "quote": "the {w} sample", "name": "sample", "kind": "thing"}]}]"#,
        "[]",
    ),
];

/// `template` with the concept spelled `word` in each of its casings.
fn spelled(template: &str, word: &str) -> String {
    let mut capital = word.chars();
    let capital = capital.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(capital).collect::<String>()
    });
    template
        .replace("{WW}", &word.to_uppercase())
        .replace("{W}", &capital)
        .replace("{w}", word)
}

/// The entity and mention decisions grounding `fixture` with the concept
/// spelled `word` makes, written back with the concept as `{w}`/`{W}`/`{WW}`
/// so spellings compare.
fn spelled_decisions(fixture: &SpellingFixture, word: &str) -> (Vec<Slot>, Vec<String>) {
    let (text, detections, facts, names) = *fixture;
    let text = spelled(text, word);
    let detections: Vec<Detected> = detections
        .iter()
        .map(|&(surface, nth, kind, score)| {
            detected(spelled(surface, word).leak(), nth, kind, score)
        })
        .collect();
    let mut facts: Vec<Value> = serde_json::from_str(&spelled(facts, word)).unwrap();
    for composed in &mut facts {
        let Value::Object(composed) = composed else {
            unreachable!()
        };
        let base = fact("", "act", json!([]), None);
        for (key, value) in base.as_object().unwrap() {
            composed.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }
    let names: Value = serde_json::from_str(&spelled(names, word)).unwrap();
    let unspell = |value: &str| {
        let upper = word.to_uppercase();
        let capital = spelled("{W}", word);
        value
            .replace(&upper, "{WW}")
            .replace(&capital, "{W}")
            .replace(word, "{w}")
    };
    let (slots, mentions) = ground_all(
        &text,
        None,
        brain_core::nodes::PrecedingTurns::none(),
        &detections,
        facts,
        names,
    );
    let mut decisions: Vec<Slot> = slots
        .into_iter()
        .map(|slot| Slot {
            cited: unspell(&slot.cited),
            name: unspell(&slot.name),
            kind: slot.kind,
            rule: slot.rule,
        })
        .collect();
    decisions.sort_unstable_by(|left, right| {
        (&left.cited, &left.name, left.kind).cmp(&(&right.cited, &right.name, right.kind))
    });
    let mut mentions: Vec<String> = mentions.iter().map(|words| unspell(words)).collect();
    mentions.sort_unstable();
    (decisions, mentions)
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

    /// Respelling a domain concept with any other word of the same shape —
    /// "dna" or "metformin" as a random lowercase token — changes no entity,
    /// literal, name or kind decision: identity never keys on the word.
    #[test]
    fn respelling_a_concept_changes_no_identity_decision(token in "[a-z]{4,9}") {
        for concept in ["dna", "metformin"] {
            for fixture in &SPELLING_FIXTURES {
                let words = [fixture.0, fixture.2, fixture.3]
                    .iter()
                    .map(|template| spelled(template, "").to_lowercase())
                    .collect::<String>();
                proptest::prop_assume!(!words.contains(&token) && !token.contains(concept));
                proptest::prop_assert_eq!(
                    spelled_decisions(fixture, concept),
                    spelled_decisions(fixture, &token),
                    "{} as {}", fixture.0, token
                );
            }
        }
    }
}

#[test]
fn a_held_common_noun_is_its_holders_individual() {
    // Chat: Joanna's turtles are her individual turtles, though classed as
    // turtle.
    let text = "Joanna's turtles love the lake.";
    let slots = ground(
        text,
        &[detected("turtles", 0, "thing", 0.9)],
        vec![fact(
            "Joanna's turtles love the lake",
            "love",
            json!([{"role": "subject", "quote": "Joanna's turtles", "name": "turtles", "kind": "thing",
                "ref": "described", "class": "turtle",
                "holder": {"quote": "Joanna", "ref": "named", "name": "Joanna"}}]),
            None,
        )],
        json!([]),
    );
    assert!(
        kinds_of(&slots, "turtles").contains(&Some("thing")),
        "{slots:#?}"
    );
}

#[test]
fn a_definite_common_noun_classed_by_itself_stays_a_description_of_no_kind() {
    // "the plan" singles out one plan but is no name: like "the contract" it
    // carries no kind and creates no entity.
    let text = "We finally agreed on the plan.";
    let slots = ground(
        text,
        &[],
        vec![fact(
            "We finally agreed on the plan",
            "agree on",
            json!([classed("object", "the plan", "plan", "plan")]),
            None,
        )],
        json!([]),
    );
    assert_eq!(kinds_of(&slots, "the plan"), [None], "{slots:#?}");
}

#[test]
fn a_common_noun_a_possessive_or_definite_article_singles_out_is_an_individual() {
    // Chat and pet-care notes: "my turtles" and "the turtles" of class turtle
    // name particular turtles even with no holder marked, unlike "pets" in
    // "allergic to pets".
    for (text, quote) in [
        ("I took my turtles to the lake this morning.", "my turtles"),
        ("Joanna feeds the turtles at the pond.", "the turtles"),
    ] {
        let slots = ground(
            text,
            &[],
            vec![fact(
                text.trim_end_matches('.'),
                "act",
                json!([classed("object", quote, "turtles", "turtle")]),
                None,
            )],
            json!([{"name": "turtles", "kind": "thing"}]),
        );
        assert!(
            slots
                .iter()
                .any(|slot| slot.cited == "turtles" && slot.kind == Some("thing")),
            "{text}: {slots:#?}"
        );
    }
}

#[test]
fn a_single_word_proper_name_still_names_an_entity() {
    // Games night, pet chat, pharmacy: a cased name, a name the memory
    // writes mid-sentence, and a lowercase drug classed by another noun.
    let cases = [
        (
            "Yesterday we played Catan for hours.",
            classed("object", "Catan", "Catan", "game"),
            "Catan",
        ),
        (
            "I named her Tilly and she sleeps on my bed.",
            classed("object", "Tilly", "Tilly", "toy"),
            "Tilly",
        ),
        (
            "The nurse gave amlodipine at noon.",
            classed("object", "amlodipine", "amlodipine", "medication"),
            "amlodipine",
        ),
    ];
    for (text, role, cited) in cases {
        let quote = text.trim_end_matches('.');
        let slots = ground(
            text,
            &[],
            vec![fact(quote, "act", json!([role]), None)],
            json!([]),
        );
        assert_eq!(
            kinds_of(&slots, cited),
            [Some("thing")],
            "{text}: {slots:#?}"
        );
    }
}

/// A chat memory by `creator` to the participants `participants`.
fn chat(text: &str, creator: &str, participants: &[&str]) -> SourceContext {
    SourceContext::new(
        brain_core::nodes::SourceContextParts {
            created_at: None,
            creator: Some(brain_core::nodes::SourceIdentity::new(creator.into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap()
    .with_utterance(
        brain_core::nodes::Utterance::new(brain_core::nodes::UtteranceParts {
            participants: participants
                .iter()
                .map(|name| brain_core::nodes::SourceIdentity::new((*name).into()).unwrap())
                .collect(),
            ..brain_core::nodes::UtteranceParts::default()
        })
        .unwrap(),
    )
}

/// The names and kinds of the slots citing `cited` after grounding `role`,
/// cited as a detected person, in a chat memory by `creator` to
/// `participants`.
fn short_form_identities(
    text: &str,
    creator: &str,
    participants: &[&str],
    roles: Value,
    detections: &[Detected],
    cited: &str,
) -> Vec<(String, Option<&'static str>)> {
    let source = chat(text, creator, participants);
    let slots = ground_in(
        text,
        Some(&source),
        brain_core::nodes::PrecedingTurns::none(),
        detections,
        vec![fact(text.trim_end_matches(['.', '!']), "act", roles, None)],
        json!([]),
    );
    identities(&slots, |slot| slot == cited)
}

#[test]
fn a_short_form_of_a_declared_participants_name_is_that_person() {
    // Chat and an on-call handoff: the speaker calls the one declared
    // listener by the start of their name.
    assert_eq!(
        short_form_identities(
            "Sounds great, Jo!",
            "Nate",
            &["Joanna", "Nate"],
            json!([kinded("recipient", "Jo", "Jo", "person")]),
            &[detected("Jo", 0, "person", 0.99)],
            "Jo",
        ),
        [("Joanna".to_owned(), Some("person"))]
    );
    assert_eq!(
        short_form_identities(
            "Thanks, Raj, the fix is live.",
            "Mei Lin",
            &["Rajesh Kumar"],
            json!([kinded("recipient", "Raj", "Raj", "person")]),
            &[detected("Raj", 0, "person", 0.95)],
            "Raj",
        ),
        [("Rajesh Kumar".to_owned(), Some("person"))]
    );
}

#[test]
fn a_short_form_binding_records_its_rule_so_it_can_be_split_off() {
    // Chat and an on-call handoff: the slot citing the short form carries
    // the short-form rule; a slot naming another person by its own name does
    // not.
    for (text, creator, participants, short, full, other) in [
        (
            "Sounds great, Jo! Later Priya will call.",
            "Nate",
            &["Joanna", "Nate"][..],
            "Jo",
            "Joanna",
            "Priya",
        ),
        (
            "Thanks, Raj! Then Ana shipped it.",
            "Mei Lin",
            &["Rajesh Kumar"][..],
            "Raj",
            "Rajesh Kumar",
            "Ana",
        ),
    ] {
        let source = chat(text, creator, participants);
        let slots = ground_in(
            text,
            Some(&source),
            brain_core::nodes::PrecedingTurns::none(),
            &[detected(short, 0, "person", 0.95)],
            vec![
                fact(
                    text.split('!').next().unwrap(),
                    "thank",
                    json!([kinded("recipient", short, short, "person")]),
                    None,
                ),
                fact(
                    text.split("! ").nth(1).unwrap().trim_end_matches('.'),
                    "act",
                    json!([kinded("subject", other, other, "person")]),
                    None,
                ),
            ],
            json!([]),
        );
        let rules: Vec<_> = slots
            .iter()
            .map(|slot| (slot.cited.as_str(), slot.name.as_str(), slot.rule))
            .collect();
        assert!(
            rules.contains(&(short, full, Some(IdentityRule::ShortForm))),
            "{text}: {rules:?}"
        );
        assert!(rules.contains(&(other, other, None)), "{text}: {rules:?}");
    }
}

#[test]
fn a_detected_span_no_composed_role_cites_stays_a_mention_in_each_domain() {
    // Clinical note, support ticket and contract: the detector labels a span
    // inside a fact's words that no role cites. It is a mention of the memory, never an entity; the same span
    // cited by a role of another fact is a referent.
    let cases = [
        (
            "Maria started metformin after the Okafor review.",
            "Maria started metformin after the Okafor review",
            json!([
                kinded("subject", "Maria", "Maria", "person"),
                kinded("object", "metformin", "metformin", "thing")
            ]),
            "Okafor",
            "person",
        ),
        (
            "Ana restarted the router during the Lumen outage.",
            "Ana restarted the router during the Lumen outage",
            json!([
                kinded("subject", "Ana", "Ana", "person"),
                kinded("object", "the router", "router", "thing")
            ]),
            "Lumen",
            "organization",
        ),
        (
            "The landlord signed the lease under Harbor Trust terms.",
            "The landlord signed the lease under Harbor Trust terms",
            json!([
                kinded("subject", "The landlord", "landlord", "person"),
                kinded("object", "the lease", "lease", "thing")
            ]),
            "Harbor Trust",
            "organization",
        ),
    ];
    for (text, quote, roles, span, kind) in cases {
        let detections = [detected(span, 0, kind, 0.95)];
        let facts = || vec![fact(quote, "act", roles.clone(), None)];
        let slots = ground(text, &detections, facts(), json!([]));
        assert!(
            identities(&slots, |cited| cited == span).is_empty(),
            "{text}: {slots:?}"
        );
        assert_eq!(
            ground_mentions(text, &detections, facts(), json!([])),
            [span],
            "{text}"
        );
        // A role of another fact citing the span makes it a referent, and
        // every occurrence of it is that referent.
        let text = format!("{text} {span} matters.");
        let slots = ground(
            &text,
            &[detected(span, 0, kind, 0.95), detected(span, 1, kind, 0.95)],
            vec![
                fact(quote, "act", roles.clone(), None),
                fact(
                    &format!("{span} matters"),
                    "matter",
                    json!([kinded("subject", span, span, kind)]),
                    None,
                ),
            ],
            json!([]),
        );
        assert_eq!(
            identities(&slots, |cited| cited == span),
            [(span.to_owned(), Some(kind))],
            "{text}: {slots:?}"
        );
        assert!(
            ground_mentions(
                &text,
                &[detected(span, 0, kind, 0.95)],
                vec![
                    fact(quote, "act", roles.clone(), None),
                    fact(
                        &format!("{span} matters"),
                        "matter",
                        json!([kinded("subject", span, span, kind)]),
                        None,
                    ),
                ],
                json!([]),
            )
            .is_empty(),
            "{text}"
        );
    }
}

#[test]
fn a_possessor_the_composer_marks_as_holder_is_a_referent_in_each_language() {
    // Chat, company filing and Spanish chat: the owner is named only as the
    // possessor of a role's referent, and the role cites the detected span
    // of the held thing. The composer's holder cites the owner, so the
    // owner's detected name is a referent, never a mention.
    let cases = [
        (
            "Joanna walked Nate's dog.",
            "Joanna walked Nate's dog",
            "Nate's dog",
            ("dog", "dog", "thing"),
            ("Nate's", "Nate", "person"),
        ),
        (
            "Acme's subsidiary Globex reported record revenue.",
            "Acme's subsidiary Globex reported record revenue",
            "Acme's subsidiary Globex",
            ("Globex", "Globex", "organization"),
            ("Acme's", "Acme", "organization"),
        ),
        (
            "Joanna paseó el perro de Nate.",
            "Joanna paseó el perro de Nate",
            "el perro de Nate",
            ("perro", "perro", "thing"),
            ("Nate", "Nate", "person"),
        ),
    ];
    for (text, quote, filler, (held, held_name, held_kind), (holder, owner, owner_kind)) in cases {
        let detections = [
            detected(held, 0, held_kind, 0.95),
            detected(owner, 0, owner_kind, 0.95),
        ];
        let object = |holder: Option<Value>| {
            let mut role = json!({"role": "object", "quote": filler, "name": held_name,
                "kind": held_kind, "ref": "described"});
            if let Some(holder) = holder {
                role["holder"] = holder;
            }
            role
        };
        let facts = |holder: Option<Value>| vec![fact(quote, "act", json!([object(holder)]), None)];
        let marked = || Some(json!({"quote": holder, "ref": "named", "name": owner}));
        assert!(
            ground_mentions(text, &detections, facts(marked()), json!([])).is_empty(),
            "{text}"
        );
        let slots = ground(text, &detections, facts(marked()), json!([]));
        assert_eq!(
            identities(&slots, |cited| cited == owner),
            [(owner.to_owned(), Some(owner_kind))],
            "{text}: {slots:?}"
        );
        // With no holder marked nothing composed cites the owner's words, so
        // they stay a mention of the memory.
        assert_eq!(
            ground_mentions(text, &detections, facts(None), json!([])),
            [owner],
            "{text}"
        );
    }
}

#[test]
fn a_short_form_stays_its_own_person_when_another_name_or_individual_conflicts() {
    // The memory names the fuller name as another person.
    assert_eq!(
        short_form_identities(
            "Jo told Joe the news.",
            "Ann",
            &["Joe"],
            json!([
                kinded("subject", "Jo", "Jo", "person"),
                kinded("recipient", "Joe", "Joe", "person")
            ]),
            &[
                detected("Jo", 0, "person", 0.95),
                detected("Joe", 0, "person", 0.95)
            ],
            "Jo",
        ),
        [("Jo".to_owned(), Some("person"))]
    );
    // Two declared individuals' names begin with it.
    assert_eq!(
        short_form_identities(
            "Thanks, Jo!",
            "Ann",
            &["Joanna", "Josh"],
            json!([kinded("recipient", "Jo", "Jo", "person")]),
            &[detected("Jo", 0, "person", 0.95)],
            "Jo",
        ),
        [("Jo".to_owned(), Some("person"))]
    );
    // The short form is itself a declared individual's name.
    assert_eq!(
        short_form_identities(
            "Thanks, Jo!",
            "Ann",
            &["Jo", "Joanna"],
            json!([kinded("recipient", "Jo", "Jo", "person")]),
            &[detected("Jo", 0, "person", 0.95)],
            "Jo",
        ),
        [("Jo".to_owned(), Some("person"))]
    );
}

#[test]
fn a_detected_pronoun_never_renames_the_referent_the_composer_names() {
    // The detector spans the pronoun as a person at full score; the composer
    // names the referent it stands for, which the memory spells.
    let text = "Max joined us in May; he is full of energy.";
    let slots = ground(
        text,
        &[detected("he", 0, "person", 1.0)],
        vec![
            fact(
                "Max joined us in May",
                "join",
                json!([kinded("subject", "Max", "Max", "thing")]),
                None,
            ),
            fact(
                "he is full of energy",
                "be full of energy",
                json!([{"role": "subject", "quote": "he", "name": "Max", "kind": "thing", "ref": "pro_form"}]),
                None,
            ),
        ],
        json!([]),
    );
    assert_eq!(
        identities(&slots, |_| true),
        [("Max".to_owned(), Some("thing"))],
        "{slots:#?}"
    );
}

#[test]
fn a_pro_form_binds_the_referent_its_memory_or_an_earlier_turn_spells_in_any_domain() {
    // Ward note, service log and a Spanish chat: the detector spans the
    // pro-form, the composer names its antecedent.
    let cases = [
        (
            "Maria Lopez was admitted on Monday; she reports less pain today.",
            "she reports less pain today",
            "report",
            ("she", 0),
            "Maria Lopez",
            "person",
            &[][..],
        ),
        (
            "payments-api failed its health check, so we restarted it.",
            "we restarted it",
            "restart",
            // The first "it" is inside "its".
            ("it", 1),
            "payments-api",
            "thing",
            &[][..],
        ),
        (
            "Ayer él perdió el tren.",
            "Ayer él perdió el tren",
            "perder",
            ("él", 0),
            "Javier",
            "person",
            &["Javier llegó tarde a la oficina."][..],
        ),
    ];
    for (text, quote, base_form, (words, nth), name, kind, turns) in cases {
        let preceding = brain_core::nodes::PrecedingTurns::new(
            turns
                .iter()
                .filter_map(|turn| brain_core::nodes::PrecedingTurn::new(Some("Nate"), turn)),
        );
        let slots = ground_in(
            text,
            None,
            &preceding,
            &[detected(words, nth, "person", 1.0)],
            vec![fact(
                quote,
                base_form,
                json!([{"role": "subject", "quote": words, "name": name, "kind": kind, "ref": "pro_form"}]),
                None,
            )],
            json!([]),
        );
        assert_eq!(
            identities(&slots, |cited| cited == words),
            [(name.to_owned(), Some(kind))],
            "{text}: {slots:#?}"
        );
    }
}
