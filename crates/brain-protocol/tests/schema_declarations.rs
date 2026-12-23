use brain_core::nodes::StructuralSlot;
use brain_protocol::schema::ops::SchemaValidationErrorWire;
use brain_protocol::schema::validator::validate_composed;
use brain_protocol::schema::{
    parse_schema, parse_schema_with_limits, render_schema_verified, validate_located,
    validate_system_schema, DetectionLabelDef, DetectionLabelGroup, LabelGroupKind, ParseError,
    Schema, SchemaItem, SchemaParseLimits, SourceSpan, ValidationError, ValidationErrorCode,
};

const BASE: &str = "namespace brain\ndefine entity_type Workpiece {}";
const LABELS: &str = r#"define label_group markings {
    kind: Entity
    labels: [z_part: "pièce" -> brain:Workpiece, a_fixture: "gabarit" -> Fixture,
             other: "named instrument"]
}"#;
const PREDICATE: &str = r#"define predicate measures {
    kind: Attribute
    subject: Entity<brain:Workpiece>
    object: Value<number>
    roles: [subject: required Entity<brain:Workpiece>, object: required number,
            unit: optional text | bool]
    aliases: ["has reading", "gauges"]
    fact_types: [Attribute]
}"#;

#[test]
fn canonical_round_trip_preserves_role_and_label_order() {
    let system = parse_schema(BASE).unwrap();
    validate_system_schema(&system).unwrap();
    let overlay =
        format!("namespace metrology\n{PREDICATE}\n{LABELS}\ndefine entity_type Fixture {{}}");
    let schema = parse_schema(&overlay).unwrap();
    validate_composed(&schema, &system).unwrap();

    let canonical = render_schema_verified(&schema).unwrap();
    let reordered = format!(
        "namespace metrology\n# declarations, aliases and union arms can be reordered\ndefine entity_type Fixture {{}}\n{LABELS}\n{}",
        PREDICATE
            .replace("\"has reading\", \"gauges\"", "\"gauges\", \"has reading\"")
            .replace("text | bool", "bool | text")
    );
    assert_eq!(
        render_schema_verified(&parse_schema(&reordered).unwrap()).unwrap(),
        canonical
    );
    let round_trip = parse_schema(&canonical).unwrap();
    validate_composed(&round_trip, &system).unwrap();
    assert_eq!(render_schema_verified(&round_trip).unwrap(), canonical);
    let [SchemaItem::EntityType(_), SchemaItem::DetectionLabelGroup(group), SchemaItem::Predicate(predicate)] =
        round_trip.items.as_slice()
    else {
        panic!("missing canonical declarations: {round_trip:?}");
    };
    assert_eq!(group.labels[0].key, "z_part");
    assert_eq!(group.labels[1].key, "a_fixture");
    assert_eq!(
        group.labels[0].entity_type.as_deref(),
        Some("brain:Workpiece")
    );
    assert_eq!(group.labels[2].entity_type, None);
    assert_eq!(predicate.roles[0].name, "subject");
    assert_eq!(predicate.roles[1].name, "object");
    assert_eq!(predicate.roles[2].name, "unit");
}

#[test]
fn structural_slot_clauses_round_trip_and_validate() {
    const CANONICAL: &str = r#"namespace metrology

define entity_type Kit {
    attributes {
    }
}

define predicate dispenses {
    kind: Relation
    object: Entity<Kit>
    roles: [
        dispenser: required Entity<Kit> slot subject,
        material: required Entity<Kit> slot object,
        dose: required quantity slot quantity of material,
        destination: optional Entity<Kit> slot destination,
        note: optional text,
    ]
    fact_types: [Relationship]
}
"#;
    let source = CANONICAL.replace(
        "slot quantity of material",
        "slot  quantity\n            of material",
    );
    let parsed = parse_schema(&source).unwrap();
    validate_located(&source, &parsed).unwrap();
    let canonical = render_schema_verified(&parsed).unwrap();
    assert_eq!(canonical, CANONICAL);
    let round_trip = parse_schema(&canonical).unwrap();
    validate_located(&canonical, &round_trip).unwrap();
    assert_eq!(render_schema_verified(&round_trip).unwrap(), CANONICAL);
    let [SchemaItem::EntityType(_), SchemaItem::Predicate(predicate)] = round_trip.items.as_slice()
    else {
        panic!("expected one entity type and one predicate: {round_trip:?}");
    };
    assert_eq!(
        predicate
            .roles
            .iter()
            .map(|role| (role.name.as_str(), role.slot, role.quantity_of.as_deref()))
            .collect::<Vec<_>>(),
        [
            ("dispenser", Some(StructuralSlot::Subject), None),
            ("material", Some(StructuralSlot::Object), None),
            ("dose", Some(StructuralSlot::Quantity), Some("material")),
            ("destination", Some(StructuralSlot::Destination), None),
            ("note", None, None),
        ]
    );

    for (before, after, line, column, length, code, message) in [
        (
            "note: optional text,",
            "note: optional Entity<Kit> slot about,",
            16,
            41,
            5,
            ValidationErrorCode::InvalidRoleShape,
            "reserved for unstructured assertions",
        ),
        (
            "dose: required quantity slot quantity",
            "dose: required quantity | text slot quantity",
            14,
            45,
            8,
            ValidationErrorCode::InvalidRoleShape,
            "does not accept every declared value kind",
        ),
        (
            "note: optional text,",
            "note: optional text slot destination,",
            16,
            34,
            11,
            ValidationErrorCode::InvalidRoleShape,
            "permits at most one role",
        ),
        (
            "of material,",
            "of missing,",
            14,
            50,
            7,
            ValidationErrorCode::UnknownSchemaReference,
            "must reference a declared role",
        ),
    ] {
        let document = CANONICAL.replace(before, after);
        let schema = parse_schema(&document).unwrap();
        let errors = validate_located(&document, &schema).unwrap_err();
        let [error] = errors.as_slice() else {
            panic!("expected one diagnostic for {after:?}: {errors:?}");
        };
        assert_eq!(error.code, code);
        assert!(error.message.contains(message), "{error:?}");
        assert_eq!(
            error.source_span,
            Some(SourceSpan {
                line,
                column,
                length
            }),
            "{error:?}"
        );
        let wire = SchemaValidationErrorWire::from(error);
        assert_eq!(
            (wire.line, wire.column, wire.length, wire.severity),
            (line, column, length, 2)
        );
    }

    for (document, expected) in [
        (
            CANONICAL.replace("    fact_types:", "    polarity: optional\n    fact_types:"),
            (18, 5),
        ),
        (
            CANONICAL.replace("slot destination,", "slot destination of material,"),
            (15, 60),
        ),
    ] {
        let error = parse_schema(&document).unwrap_err();
        let wire = SchemaValidationErrorWire::from(&error);
        assert_eq!(wire.code, "Syntax", "{error:?}");
        assert_eq!((wire.line, wire.column), expected, "{error:?}");
    }

    let unknown = CANONICAL.replace("slot destination,", "slot storage,");
    let error = parse_schema(&unknown).unwrap_err();
    let wire = SchemaValidationErrorWire::from(&error);
    assert_eq!(
        (
            wire.code.as_str(),
            wire.line,
            wire.column,
            wire.length,
            wire.severity
        ),
        ("InvalidRoleShape", 15, 48, 7, 2),
        "{error:?}"
    );
}

#[test]
fn schema_errors_keep_their_typed_codes() {
    let system = parse_schema(BASE).unwrap();
    for (declaration, code, wire_code) in [
        (
            "define entity_type Workpiece {}",
            ValidationErrorCode::SchemaNameConflict,
            "SchemaNameConflict",
        ),
        (
            "define label_group invalid { kind: Quantity labels: [sample: \"sample\" -> brain:Workpiece] }",
            ValidationErrorCode::InvalidLabelGroup,
            "InvalidLabelGroup",
        ),
        (
            "define label_group invalid { kind: Entity labels: [sample: \"sample\" -> missing:Workpiece] }",
            ValidationErrorCode::UnknownSchemaReference,
            "UnknownSchemaReference",
        ),
        (
            "define predicate measures { kind: Attribute object: Value<number> roles: [object: optional text] }",
            ValidationErrorCode::InvalidRoleShape,
            "InvalidRoleShape",
        ),
    ] {
        let schema = parse_schema(&format!("namespace metrology\n{declaration}")).unwrap();
        let errors = validate_composed(&schema, &system).unwrap_err();
        let error = errors.iter().find(|error| error.code == code).unwrap_or_else(|| {
            panic!("expected {code:?}, got {errors:?}")
        });
        let wire = SchemaValidationErrorWire::from(error);
        assert_eq!(wire.code, wire_code);
        assert_eq!(wire.severity, 2);
    }

    let source =
        "namespace metrology\ndefine entity_type Fixture {}\ndefine entity_type Fixture {}";
    let located = validate_located(source, &parse_schema(source).unwrap()).unwrap_err();
    let duplicate = located
        .iter()
        .find(|error| error.code == ValidationErrorCode::DuplicateDefinition)
        .unwrap();
    let wire = SchemaValidationErrorWire::from(duplicate);
    assert!(
        wire.line > 1 && wire.column > 0 && wire.length > 0,
        "{wire:?}"
    );
}

fn assert_parse_budget(source: &str, limits: SchemaParseLimits, resource: &str) {
    let error = parse_schema_with_limits(source, limits).unwrap_err();
    assert!(
        matches!(&error, ParseError::BudgetExceeded { message, .. } if message.contains(resource)),
        "{error:?}"
    );
    let wire = SchemaValidationErrorWire::from(&error);
    assert_eq!(wire.code, "SchemaBudgetExceeded");
    assert_eq!(wire.severity, 2);
    assert!(wire.line > 0 && wire.column > 0);
}

#[test]
fn parser_enforces_byte_nesting_and_work_boundaries() {
    let source = format!("namespace metrology\n{LABELS}");
    let limits = SchemaParseLimits {
        max_document_bytes: source.len(),
        max_declaration_bytes: source.len(),
        max_nesting_depth: 2,
        ..SchemaParseLimits::default()
    };
    parse_schema_with_limits(&source, limits).unwrap();
    assert_parse_budget(
        &source,
        SchemaParseLimits {
            max_document_bytes: source.len() - 1,
            ..limits
        },
        "document bytes",
    );
    assert_parse_budget(
        &source,
        SchemaParseLimits {
            max_declaration_bytes: source.len() - 1,
            ..limits
        },
        "declaration bytes",
    );
    assert_parse_budget(
        &source,
        SchemaParseLimits {
            max_nesting_depth: 1,
            ..limits
        },
        "nesting depth",
    );

    let minimum_work = (1..=128)
        .find(|&max_work| {
            parse_schema_with_limits(&source, SchemaParseLimits { max_work, ..limits }).is_ok()
        })
        .expect("the small document fits a bounded parser workload");
    assert_parse_budget(
        &source,
        SchemaParseLimits {
            max_work: minimum_work - 1,
            ..limits
        },
        "parser work",
    );
    assert_parse_budget(
        &" ".repeat(brain_protocol::MAX_PAYLOAD_BYTES + 1),
        SchemaParseLimits {
            max_document_bytes: usize::MAX,
            max_declaration_bytes: usize::MAX,
            ..limits
        },
        "document bytes",
    );
}

/// A comment line of `bytes` bytes, newline included.
fn comment_line(bytes: usize) -> String {
    format!("#{}\n", "c".repeat(bytes - 2))
}

#[test]
fn comments_are_not_charged_against_the_declaration_budget() {
    let declarations = format!("namespace metrology\n{LABELS}");
    let commented = format!(
        "{}{declarations}{}",
        comment_line(64 * 1024),
        comment_line(64 * 1024)
    );
    assert_eq!(
        brain_protocol::schema::schema_declaration_bytes(&commented).unwrap(),
        declarations.len()
    );
    let limits = SchemaParseLimits {
        max_document_bytes: commented.len(),
        max_declaration_bytes: declarations.len(),
        ..SchemaParseLimits::default()
    };
    let schema = parse_schema_with_limits(&commented, limits).unwrap();
    assert_eq!(schema.source.as_deref(), Some(commented.as_str()));
    assert_parse_budget(
        &commented,
        SchemaParseLimits {
            max_declaration_bytes: declarations.len() - 1,
            ..limits
        },
        "declaration bytes",
    );
}

#[test]
fn a_comment_beyond_the_document_cap_is_refused() {
    let declarations = format!("namespace metrology\n{LABELS}");
    let commented = format!("{declarations}{}", comment_line(256 * 1024));
    assert_parse_budget(
        &commented,
        SchemaParseLimits {
            max_document_bytes: commented.len() - 1,
            max_declaration_bytes: declarations.len(),
            ..SchemaParseLimits::default()
        },
        "document bytes",
    );
    assert_parse_budget(
        &comment_line(brain_protocol::MAX_PAYLOAD_BYTES + 1),
        SchemaParseLimits {
            max_document_bytes: usize::MAX,
            max_declaration_bytes: 0,
            ..SchemaParseLimits::default()
        },
        "document bytes",
    );
}

fn ordinal_group(namespace: &str, first: usize, end: usize) -> Schema {
    Schema {
        namespace: namespace.to_owned(),
        items: vec![SchemaItem::DetectionLabelGroup(DetectionLabelGroup {
            name: format!("{namespace}_samples"),
            kind: LabelGroupKind::Quantity,
            labels: (first..end)
                .map(|ordinal| DetectionLabelDef {
                    key: format!("sample_{ordinal}"),
                    prompt: format!("{ordinal}"),
                    entity_type: None,
                    agent: false,
                })
                .collect(),
        })],
        ..Schema::default()
    }
}

#[test]
fn composed_label_ordinals_share_one_budget() {
    let capacity = usize::from(u16::MAX) + 1;
    let system = ordinal_group("brain", 0, capacity / 2);
    let mut overlay = ordinal_group("metrology", capacity / 2, capacity);
    validate_composed(&overlay, &system).unwrap();
    let SchemaItem::DetectionLabelGroup(group) = &mut overlay.items[0] else {
        unreachable!();
    };
    group.labels.push(DetectionLabelDef {
        key: format!("sample_{capacity}"),
        prompt: capacity.to_string(),
        entity_type: None,
        agent: false,
    });
    assert_eq!(
        validate_composed(&overlay, &system).unwrap_err()[0].code,
        ValidationErrorCode::SchemaBudgetExceeded
    );
}

#[test]
fn detection_label_prompt_budget_counts_utf8_bytes() {
    let prompt = "é".repeat(512);
    let document = |tail: &str| {
        format!(
            "namespace metrology\ndefine label_group readings {{ kind: Quantity labels: [sample: \"{prompt}{tail}\"] }}"
        )
    };
    let at_limit = document("");
    validate_located(&at_limit, &parse_schema(&at_limit).unwrap()).unwrap();
    let above_limit = document("x");
    let errors = validate_located(&above_limit, &parse_schema(&above_limit).unwrap()).unwrap_err();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].code, ValidationErrorCode::InvalidLabelGroup);
}

#[test]
fn wire_diagnostics_bound_count_and_utf8_bytes() {
    let errors: Vec<_> = (0..80)
        .map(|index| ValidationError {
            code: ValidationErrorCode::InvalidLabelGroup,
            message: format!("x{}", "界".repeat(400)),
            source_span: Some(SourceSpan {
                line: index + 1,
                column: 3,
                length: 4,
            }),
        })
        .collect();
    let wire = SchemaValidationErrorWire::from_validation_errors(&errors);
    assert_eq!(wire.len(), 64);
    for (index, diagnostic) in wire.iter().enumerate() {
        assert_eq!(diagnostic.code, "InvalidLabelGroup");
        assert_eq!(diagnostic.severity, 2);
        assert_eq!(
            (diagnostic.line, diagnostic.column, diagnostic.length),
            (index as u32 + 1, 3, 4)
        );
        assert_eq!(diagnostic.message.len(), 1024);
        assert!(errors[index].message.starts_with(&diagnostic.message));
    }
}
