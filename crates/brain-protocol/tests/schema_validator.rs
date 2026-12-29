//! Schema validator integration tests.

use brain_protocol::schema::{
    parse_schema, validate, AttrType, AttributeDecl, CardinalityAst, EntityTypeDef, ExtractorDef,
    ExtractorField, ExtractorKindAst, ExtractorTarget, HierarchyTierAst, LiteralValue,
    ObjectTypeDecl, PredicateDef, RelationTypeDef, Schema, SchemaItem, StatementKindAst,
    ValidationErrorCode,
};

fn person_entity() -> SchemaItem {
    SchemaItem::EntityType(EntityTypeDef {
        name: "Person".into(),
        attributes: vec![],
        gliner_label: None,
    })
}

fn s_with_items(items: Vec<SchemaItem>) -> Schema {
    Schema {
        namespace: "acme".into(),
        source: None,
        items,
    }
}

fn assert_has_code(schema: &Schema, code: ValidationErrorCode) {
    let errs = validate(schema).expect_err("expected validation error");
    assert!(
        errs.iter().any(|e| e.code == code),
        "expected {code:?}, got {errs:#?}"
    );
}

#[test]
fn declared_names_are_limited_to_64_characters() {
    let declarations = [
        ("entity_type", "{}", 'P'),
        ("predicate", "{ kind: Preference object: Value<text> }", 'p'),
        (
            "relation_type",
            "{ from: Person to: Person cardinality: many-to-one }",
            'r',
        ),
        (
            "extractor",
            r"{ kind: pattern target: entity Person patterns [ /Person/ ] confidence: 0.7 }",
            'e',
        ),
    ];
    for (kind, body, letter) in declarations {
        let schema_with_name_len = |len| {
            let name = letter.to_string().repeat(len);
            parse_schema(&format!(
                "namespace acme\ndefine entity_type Person {{}}\ndefine {kind} {name} {body}\n"
            ))
            .expect("parse declaration")
        };

        validate(&schema_with_name_len(64)).expect("accept a 64-character declaration name");
        let errors = validate(&schema_with_name_len(65)).expect_err("refuse a 65-character name");
        assert!(
            errors.iter().any(|error| {
                error.code == ValidationErrorCode::NameTooLong && error.message.contains("64")
            }),
            "expected a 64-character limit for {kind}, got {errors:?}",
        );
    }
}

#[test]
fn invalid_relation_type_names_fail_validation() {
    for name in ["Person", "reports-To"] {
        let schema = s_with_items(vec![
            person_entity(),
            SchemaItem::RelationType(RelationTypeDef {
                name: name.into(),
                from_type: "Person".into(),
                to_type: "Person".into(),
                cardinality: CardinalityAst::ManyToOne,
                symmetric: false,
                hierarchy: None,
                properties: vec![],
                description: None,
            }),
        ]);
        assert_has_code(&schema, ValidationErrorCode::NameInvalidIdentifier);
    }
}

#[test]
fn predicate_name_validation_preserves_unicode_and_character_rules() {
    let schema_with_predicate_name = |name: &str| {
        s_with_items(vec![SchemaItem::Predicate(PredicateDef {
            subject: None,
            name: name.into(),
            kind: StatementKindAst::Preference,
            object: ObjectTypeDecl::Value {
                value_type: AttrType::Text,
            },
            stateful: None,
            volatile: false,
            agent_holder: false,
            description: None,
            retention: None,
            roles: Vec::new(),
            aliases: Vec::new(),
            inverse: None,
            relation: None,
            fact_types: Vec::new(),
        })])
    };

    validate(&schema_with_predicate_name("作用于")).expect("accept a Unicode predicate name");
    for name in ["作用:于", "作用 于", "作用\u{0000}于", "_作用于", "作用.于"] {
        assert_has_code(
            &schema_with_predicate_name(name),
            ValidationErrorCode::NameInvalidIdentifier,
        );
    }
}

#[test]
fn missing_namespace_fails() {
    let mut s = s_with_items(vec![person_entity()]);
    s.namespace.clear();
    assert_has_code(&s, ValidationErrorCode::NamespaceMissing);
}

#[test]
fn reserved_brain_namespace_fails() {
    let schema = parse_schema("namespace brain\n").expect("parse reserved namespace");
    let errors = validate(&schema).expect_err("reserved namespace must be refused");
    assert!(errors.iter().any(|error| {
        error.code == ValidationErrorCode::NamespaceInvalidIdentifier
            && error.message.contains("reserved")
    }));
}

#[test]
fn registry_namespace_names_parse_and_validate() {
    let max_length = "a".repeat(64);
    for name in ["acme-co", "1acme", max_length.as_str()] {
        let schema =
            parse_schema(&format!("namespace {name}\nuse {name}.Person\n")).expect("parse schema");
        let validated = validate(&schema).expect("validate registry namespace name");
        assert_eq!(validated.as_schema().namespace, name);
    }
}

#[test]
fn oversized_namespace_name_fails_validation() {
    let name = "a".repeat(65);
    let schema = parse_schema(&format!("namespace {name}\n")).expect("parse oversized namespace");
    assert_has_code(&schema, ValidationErrorCode::NamespaceInvalidIdentifier);
}

#[test]
fn invalid_namespace_characters_fail_parsing_and_ast_validation() {
    for name in ["Acme", "-x"] {
        assert!(parse_schema(&format!("namespace {name}\n")).is_err());
        assert!(parse_schema(&format!("namespace acme\nuse {name}.Person\n")).is_err());

        let schema = Schema {
            namespace: name.into(),
            ..Schema::default()
        };
        assert_has_code(&schema, ValidationErrorCode::NamespaceInvalidIdentifier);
    }
    assert!(parse_schema("namespace acme\nuse acme.1Person\n").is_err());
}

#[test]
fn duplicate_entity_type_fails() {
    let s = s_with_items(vec![person_entity(), person_entity()]);
    assert_has_code(&s, ValidationErrorCode::DuplicateDefinition);
}

#[test]
fn duplicate_predicate_fails() {
    let p = || {
        SchemaItem::Predicate(PredicateDef {
            subject: None,
            name: "prefers".into(),
            kind: StatementKindAst::Preference,
            object: ObjectTypeDecl::Value {
                value_type: AttrType::Text,
            },
            stateful: None,
            volatile: false,
            agent_holder: false,
            description: None,
            retention: None,
            roles: Vec::new(),
            aliases: Vec::new(),
            inverse: None,
            relation: None,
            fact_types: Vec::new(),
        })
    };
    let s = s_with_items(vec![p(), p()]);
    assert_has_code(&s, ValidationErrorCode::DuplicateDefinition);
}

#[test]
fn unresolved_relation_from_type_fails() {
    let rel = SchemaItem::RelationType(RelationTypeDef {
        name: "managed_by".into(),
        from_type: "Persoon".into(), // typo
        to_type: "Person".into(),
        cardinality: CardinalityAst::ManyToOne,
        symmetric: false,
        hierarchy: None,
        properties: vec![],
        description: None,
    });
    let s = s_with_items(vec![person_entity(), rel]);
    assert_has_code(&s, ValidationErrorCode::UnresolvedTypeRef);
}

#[test]
fn preference_entity_object_mismatches() {
    let p = SchemaItem::Predicate(PredicateDef {
        subject: None,
        name: "prefers".into(),
        kind: StatementKindAst::Preference,
        object: ObjectTypeDecl::Entity {
            entity_type: "Person".into(),
        },
        stateful: None,
        volatile: false,
        agent_holder: false,
        description: None,
        retention: None,
        roles: Vec::new(),
        aliases: Vec::new(),
        inverse: None,
        relation: None,
        fact_types: Vec::new(),
    });
    let s = s_with_items(vec![person_entity(), p]);
    assert_has_code(&s, ValidationErrorCode::PredicateKindObjectMismatch);
}

#[test]
fn event_statement_object_mismatches() {
    let p = SchemaItem::Predicate(PredicateDef {
        subject: None,
        name: "scheduled".into(),
        kind: StatementKindAst::Event,
        object: ObjectTypeDecl::Statement,
        stateful: None,
        volatile: false,
        agent_holder: false,
        description: None,
        retention: None,
        roles: Vec::new(),
        aliases: Vec::new(),
        inverse: None,
        relation: None,
        fact_types: Vec::new(),
    });
    let s = s_with_items(vec![p]);
    assert_has_code(&s, ValidationErrorCode::PredicateKindObjectMismatch);
}

#[test]
fn one_to_many_symmetric_invalid() {
    let rel = SchemaItem::RelationType(RelationTypeDef {
        name: "managed_by".into(),
        from_type: "Person".into(),
        to_type: "Person".into(),
        cardinality: CardinalityAst::OneToMany,
        symmetric: true,
        hierarchy: None,
        properties: vec![],
        description: None,
    });
    let s = s_with_items(vec![person_entity(), rel]);
    assert_has_code(&s, ValidationErrorCode::RelationCardinalitySymmetricInvalid);
}

#[test]
fn unique_on_ref_invalid() {
    let entity = SchemaItem::EntityType(EntityTypeDef {
        name: "Doc".into(),
        gliner_label: None,
        attributes: vec![AttributeDecl {
            name: "owner".into(),
            attr_type: AttrType::Ref {
                target: "Person".into(),
            },
            required: false,
            unique: true,
            indexed: false,
            default: None,
        }],
    });
    let s = s_with_items(vec![person_entity(), entity]);
    assert_has_code(&s, ValidationErrorCode::AttributeUniqueOnRefType);
}

#[test]
fn default_type_mismatch_fails() {
    let entity = SchemaItem::EntityType(EntityTypeDef {
        name: "Doc".into(),
        gliner_label: None,
        attributes: vec![AttributeDecl {
            name: "title".into(),
            attr_type: AttrType::Text,
            required: false,
            unique: false,
            indexed: false,
            default: Some(LiteralValue::Number(42.0)),
        }],
    });
    let s = s_with_items(vec![entity]);
    assert_has_code(&s, ValidationErrorCode::DefaultIncompatibleWithType);
}

#[test]
fn pattern_extractor_without_patterns_fails() {
    let ext = SchemaItem::Extractor(ExtractorDef {
        name: "no_patterns".into(),
        kind: ExtractorKindAst::Pattern,
        target: ExtractorTarget::Entity {
            entity_type: "Person".into(),
        },
        fields: vec![ExtractorField::Confidence(0.5)],
    });
    let s = s_with_items(vec![person_entity(), ext]);
    assert_has_code(&s, ValidationErrorCode::ExtractorMissingRequired);
}

#[test]
fn duplicate_extractor_field_fails() {
    let ext = SchemaItem::Extractor(ExtractorDef {
        name: "two_models".into(),
        kind: ExtractorKindAst::Llm,
        target: ExtractorTarget::Statement {
            kind: StatementKindAst::Fact,
        },
        fields: vec![
            ExtractorField::Model("a".into()),
            ExtractorField::Model("b".into()),
            ExtractorField::Prompt("p".into()),
        ],
    });
    let s = s_with_items(vec![ext]);
    assert_has_code(&s, ValidationErrorCode::ExtractorDuplicateField);
}

#[test]
fn confidence_threshold_out_of_range_fails() {
    let ext = SchemaItem::Extractor(ExtractorDef {
        name: "bad_conf".into(),
        kind: ExtractorKindAst::Llm,
        target: ExtractorTarget::Statement {
            kind: StatementKindAst::Fact,
        },
        fields: vec![
            ExtractorField::Model("m".into()),
            ExtractorField::Prompt("p".into()),
            ExtractorField::ConfidenceThreshold(1.5),
        ],
    });
    let s = s_with_items(vec![ext]);
    assert_has_code(&s, ValidationErrorCode::ExtractorInvalidConfig);
}

#[test]
fn any_as_relation_endpoint_resolves() {
    let rel = SchemaItem::RelationType(RelationTypeDef {
        name: "related_to".into(),
        from_type: "Any".into(),
        to_type: "Any".into(),
        cardinality: CardinalityAst::ManyToMany,
        symmetric: true,
        hierarchy: None,
        properties: vec![],
        description: None,
    });
    let s = s_with_items(vec![rel]);
    validate(&s).expect("Any endpoints should validate");
}

#[test]
fn full_example_schema_validates() {
    let src = r#"
        namespace acme

        define entity_type Person {
            attributes {
                email: text optional unique
                role:  text optional
            }
        }
        define entity_type Project {
            attributes {
                slug: text required unique
            }
        }
        define predicate prefers {
            kind: Preference
            object: Value<text>
        }
        define predicate role {
            kind: Fact
            object: Value<text>
        }
        define relation_type managed_by {
            from: Person
            to: Person
            cardinality: many-to-one
        }
        define relation_type owns {
            from: Person
            to: Project
            cardinality: many-to-many
        }
        define extractor person_mentions {
            kind: pattern
            target: entity Person
            patterns [ /\b([A-Z][a-z]+)\b/ ]
            confidence: 0.7
        }
    "#;
    let schema = parse_schema(src).expect("parse");
    let validated = validate(&schema).expect("validate");
    assert_eq!(validated.as_schema().namespace, "acme");
}

#[test]
fn classifier_extractor_requires_model() {
    let ext = SchemaItem::Extractor(ExtractorDef {
        name: "no_model".into(),
        kind: ExtractorKindAst::Classifier,
        target: ExtractorTarget::Statement {
            kind: StatementKindAst::Fact,
        },
        fields: vec![ExtractorField::ConfidenceThreshold(0.5)],
    });
    let s = s_with_items(vec![ext]);
    assert_has_code(&s, ValidationErrorCode::ExtractorMissingRequired);
}

// ---------------------------------------------------------------------------
// §6a — a hierarchy is a tier-gated declaration.
// ---------------------------------------------------------------------------

/// A hierarchy edge changes how truth resolves for every space in the
/// namespace, so a declaration below `asserted` is refused rather than
/// silently downgraded to a plain relation type.
#[test]
fn hierarchy_below_asserted_is_refused() {
    for tier in [HierarchyTierAst::Reported, HierarchyTierAst::Observed] {
        let s = s_with_items(vec![
            person_entity(),
            SchemaItem::RelationType(RelationTypeDef {
                name: "within".into(),
                from_type: "Person".into(),
                to_type: "Person".into(),
                cardinality: CardinalityAst::ManyToOne,
                symmetric: false,
                hierarchy: Some(tier),
                properties: vec![],
                description: None,
            }),
        ]);
        assert_has_code(&s, ValidationErrorCode::RelationHierarchyTierTooLow);
    }
}

/// The two tiers the architecture admits validate.
#[test]
fn hierarchy_at_asserted_or_curated_validates() {
    for tier in [HierarchyTierAst::Asserted, HierarchyTierAst::Curated] {
        let s = s_with_items(vec![
            person_entity(),
            SchemaItem::RelationType(RelationTypeDef {
                name: "within".into(),
                from_type: "Person".into(),
                to_type: "Person".into(),
                cardinality: CardinalityAst::ManyToOne,
                symmetric: false,
                hierarchy: Some(tier),
                properties: vec![],
                description: None,
            }),
        ]);
        validate(&s).expect("a hierarchy at an admitted tier validates");
    }
}
