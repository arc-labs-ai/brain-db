//! Pest-driven schema DSL parser.
//!
//! Entry point: [`parse_schema`]. The parser consumes a single
//! schema document and produces the value-typed [`Schema`] from
//! [`super::ast`]. The original input text is preserved in
//! `Schema.source`.

use std::collections::HashSet;

use brain_core::nodes::StructuralSlot;
use pest::iterators::Pair;
use pest::Parser as _;

use crate::schema::ast::{
    structural_slot_from_name, AttrType, AttributeDecl, CacheConfig, CardinalityAst, ConditionExpr,
    ConditionOp, ConditionValue, CostExpr, CostUnit, DetectionLabelDef, DetectionLabelGroup,
    DurationAst, DurationUnit, EntityTypeDef, ExtractorDef, ExtractorField, ExtractorKindAst,
    ExtractorTarget, FactTypeAst, HierarchyTierAst, KindCardinalityAst, KindDef, LabelGroupKind,
    LiteralValue, ObjectKindAst, ObjectTypeDecl, PredicateDef, PredicateInverseDef,
    PredicateRelationDef, PredicateRoleDef, RelationTypeDef, ResolverConfig, RoleMultiplicity,
    RoleValueShape, Schema, SchemaItem, StatementKindAst, SubjectTypeDecl, TemporalModelAst,
    TriggerExpr,
};
use crate::schema::parse_error::ParseError;

#[derive(pest_derive::Parser)]
#[grammar = "schema/grammar.pest"]
struct SchemaParser;

/// Maximum bracket-nesting depth accepted in a schema document.
///
/// The grammar has mutually-recursive rules with no built-in bound —
/// `condition_paren` (`( ... )`) and the JSON capture rules
/// (`json_nested_object` / `json_nested_array`) each descend once per
/// bracket. pest parses by recursive descent, so a document with deeply
/// nested brackets recurses once per level and overflows the native
/// stack, aborting the whole process (all shards/tenants) — an
/// availability failure reachable from any low-privilege caller via
/// `SCHEMA_VALIDATE` / `SCHEMA_UPLOAD`.
///
/// A stack overflow cannot be caught, so it must be prevented before the
/// document reaches pest. 64 is far above anything a legitimate schema
/// needs — real `where` conditions nest a handful of parens deep and JSON
/// `schema:` bodies a dozen or so, while the enclosing `define … { }`
/// blocks never accumulate across items — yet far below the tens of
/// thousands of frames that would overflow the 8 MiB stack.
const MAX_NESTING_DEPTH: usize = 64;
const MAX_PARSE_WORK: usize = 1 << 18;
const MAX_CONDITION_OPERATORS: usize = 64;

/// Structural ceilings shared by embedded and uploaded schema documents.
///
/// `max_document_bytes` bounds the whole document, comments included.
/// `max_declaration_bytes` bounds the bytes outside comments, which are the
/// only bytes the parser turns into pairs, AST and verification work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchemaParseLimits {
    pub max_document_bytes: usize,
    pub max_declaration_bytes: usize,
    pub max_nesting_depth: usize,
    pub max_work: usize,
}

impl Default for SchemaParseLimits {
    fn default() -> Self {
        Self {
            max_document_bytes: crate::MAX_PAYLOAD_BYTES,
            max_declaration_bytes: crate::MAX_PAYLOAD_BYTES,
            max_nesting_depth: MAX_NESTING_DEPTH,
            max_work: MAX_PARSE_WORK,
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------

/// The bytes of a schema document outside its comments, under the protocol
/// ceilings.
pub fn schema_declaration_bytes(input: &str) -> Result<usize, ParseError> {
    check_structure(input, SchemaParseLimits::default())
}

/// Comments, regexes and heredocs are opaque outside JSON captures. Returns
/// the document's declaration bytes: every byte outside a comment.
fn check_structure(input: &str, limits: SchemaParseLimits) -> Result<usize, ParseError> {
    let max_document_bytes = limits.max_document_bytes.min(crate::MAX_PAYLOAD_BYTES);
    if input.len() > max_document_bytes {
        return Err(budget_error((1, 1), "document bytes", max_document_bytes));
    }
    let max_declaration_bytes = limits.max_declaration_bytes.min(max_document_bytes);
    let max_depth = limits.max_nesting_depth.min(MAX_NESTING_DEPTH);
    let max_work = limits.max_work.min(MAX_PARSE_WORK);
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut depth = 0usize;
    let mut json_depth = None;
    let mut json_opener = None;
    let mut significant_end = 0;
    let mut failed_regex_end = 0;
    let mut work = 0;
    let mut comment_bytes = 0;

    while i < len {
        let byte = bytes[i];
        match byte {
            b'\n' => {
                line += 1;
                col = 1;
                i += 1;
                continue;
            }
            b' ' | b'\t' | b'\r' => {
                col += 1;
                i += 1;
                continue;
            }
            b'#' if json_depth.is_none() => {
                let start = i;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
                // A comment runs through the newline that ends it.
                comment_bytes += (i - start) + usize::from(i < len);
                continue;
            }
            _ => {}
        }

        if i - comment_bytes >= max_declaration_bytes {
            return Err(budget_error(
                (line, col),
                "declaration bytes",
                max_declaration_bytes,
            ));
        }

        let within_word =
            is_word_byte(byte) && i == significant_end && i > 0 && is_word_byte(bytes[i - 1]);
        if !within_word {
            work += 1;
            if work > max_work {
                return Err(budget_error((line, col), "parser work", max_work));
            }
        }

        let opens_json = json_opener.take() == Some(byte);
        match byte {
            b':' if json_depth.is_none() => {
                // Extractor fields may immediately follow a preceding value.
                let preceding = &bytes[..significant_end];
                json_opener = if preceding.ends_with(b"schema") {
                    Some(b'{')
                } else if preceding.ends_with(b"examples") {
                    Some(b'[')
                } else {
                    None
                };
                col += 1;
                i += 1;
            }
            b'"' => {
                if json_depth.is_none() && bytes[i..].starts_with(b"\"\"\"") {
                    // Triple-quoted heredoc: opaque until the next `"""`.
                    i += 3;
                    col += 3;
                    while i < len {
                        if bytes[i] == b'"'
                            && i + 2 < len
                            && bytes[i + 1] == b'"'
                            && bytes[i + 2] == b'"'
                        {
                            i += 3;
                            col += 3;
                            break;
                        }
                        if bytes[i] == b'\n' {
                            line += 1;
                            col = 1;
                        } else {
                            col += 1;
                        }
                        i += 1;
                    }
                } else {
                    // Double-quoted string with backslash escapes.
                    i += 1;
                    col += 1;
                    while i < len {
                        match bytes[i] {
                            b'\\' => {
                                i += 2;
                                col += 2;
                            }
                            b'"' => {
                                i += 1;
                                col += 1;
                                break;
                            }
                            b'\n' => {
                                line += 1;
                                col = 1;
                                i += 1;
                            }
                            _ => {
                                col += 1;
                                i += 1;
                            }
                        }
                    }
                }
            }
            b'/' if json_depth.is_none() && i >= failed_regex_end => {
                let mut j = i + 1;
                let mut regex_line = line;
                let mut regex_col = col + 1;
                while j < len {
                    match bytes[j] {
                        b'\\' if bytes.get(j + 1) == Some(&b'\n') => {
                            j += 2;
                            regex_line += 1;
                            regex_col = 1;
                        }
                        b'\\' => {
                            j += 2;
                            regex_col += 2;
                        }
                        b'/' | b'\n' => break,
                        _ => {
                            j += 1;
                            regex_col += 1;
                        }
                    }
                }
                if bytes.get(j) == Some(&b'/') {
                    line = regex_line;
                    col = regex_col + 1;
                    i = j + 1;
                } else {
                    // Each slash passed by this search is escaped and has
                    // the same closing-delimiter search suffix.
                    failed_regex_end = j;
                    col += 1;
                    i += 1;
                }
            }
            b'(' | b')' if json_depth.is_some() => {
                col += 1;
                i += 1;
            }
            b'(' | b'[' | b'{' => {
                if opens_json {
                    json_depth = Some(depth);
                }
                depth += 1;
                if depth > max_depth {
                    return Err(budget_error(
                        (line, col),
                        "bracket nesting depth",
                        max_depth,
                    ));
                }
                col += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                if json_depth == Some(depth) {
                    json_depth = None;
                }
                col += 1;
                i += 1;
            }
            _ => {
                col += 1;
                i += 1;
            }
        }
        significant_end = i.min(len);
    }

    let declaration_bytes = len - comment_bytes;
    if declaration_bytes > max_declaration_bytes {
        return Err(budget_error(
            (line, col),
            "declaration bytes",
            max_declaration_bytes,
        ));
    }
    Ok(declaration_bytes)
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn budget_error((line, col): (usize, usize), subject: &str, limit: usize) -> ParseError {
    ParseError::BudgetExceeded {
        line,
        col,
        message: format!("{subject} exceeds maximum of {limit}"),
    }
}

/// Parse a schema document into an AST. Source text is preserved in
/// `Schema.source`. Returns a structured [`ParseError`] with 1-based
/// line/col on failure.
pub fn parse_schema(input: &str) -> Result<Schema, ParseError> {
    parse_schema_with_limits(input, SchemaParseLimits::default())
}

/// Parse with caller-supplied ceilings no greater than the protocol ceilings.
pub fn parse_schema_with_limits(
    input: &str,
    limits: SchemaParseLimits,
) -> Result<Schema, ParseError> {
    check_structure(input, limits)?;

    let mut pairs = SchemaParser::parse(Rule::schema, input).map_err(map_pest_error)?;
    let max_work = limits.max_work.min(MAX_PARSE_WORK);
    if let Some(pair) = pairs.clone().flatten().nth(max_work) {
        return Err(budget_error(pair.line_col(), "parser work", max_work));
    }
    let schema_pair = pairs
        .next()
        .expect("Rule::schema always yields exactly one pair");

    let mut schema = Schema {
        source: Some(input.to_string()),
        ..Schema::default()
    };
    let mut saw_namespace = false;

    for inner in schema_pair.into_inner() {
        match inner.as_rule() {
            Rule::namespace_decl => {
                if saw_namespace {
                    return Err(duplicate_field(&inner, "namespace"));
                }
                saw_namespace = true;
                schema.namespace = parse_namespace_decl(inner);
            }
            Rule::use_decl => {
                // The parser accepts and discards the import declaration.
                let _ = inner;
            }
            Rule::entity_type_def => {
                schema
                    .items
                    .push(SchemaItem::EntityType(parse_entity_type_def(inner)?));
            }
            Rule::label_group_def => {
                schema
                    .items
                    .push(SchemaItem::DetectionLabelGroup(parse_label_group_def(
                        inner,
                    )?));
            }
            Rule::kind_def => {
                schema.items.push(SchemaItem::Kind(parse_kind_def(inner)?));
            }
            Rule::predicate_def => {
                schema
                    .items
                    .push(SchemaItem::Predicate(parse_predicate_def(inner)?));
            }
            Rule::relation_type_def => {
                schema
                    .items
                    .push(SchemaItem::RelationType(parse_relation_type_def(inner)?));
            }
            Rule::extractor_def => {
                schema
                    .items
                    .push(SchemaItem::Extractor(parse_extractor_def(inner)?));
            }
            Rule::EOI => {}
            other => unreachable!("unexpected top-level rule {other:?}"),
        }
    }

    Ok(schema)
}

// ---------------------------------------------------------------------------
// Top-level item parsers.
// ---------------------------------------------------------------------------

fn parse_namespace_decl(pair: Pair<'_, Rule>) -> String {
    let name = pair
        .into_inner()
        .next()
        .expect("namespace_decl always has a namespace_name child");
    name.as_str().to_string()
}

fn parse_entity_type_def(pair: Pair<'_, Rule>) -> Result<EntityTypeDef, ParseError> {
    let mut def = EntityTypeDef::default();
    let mut seen = HashSet::new();
    for inner in pair.into_inner() {
        if !seen.insert(inner.as_rule()) {
            return Err(duplicate_field(&inner, field_name(&inner)));
        }
        match inner.as_rule() {
            Rule::identifier => def.name = inner.as_str().to_string(),
            Rule::gliner_label_field => {
                def.gliner_label = Some(unquote_string(field_value(inner)));
            }
            Rule::attributes_block => {
                for attr in inner.into_inner() {
                    if attr.as_rule() == Rule::attribute_decl {
                        def.attributes.push(parse_attribute_decl(attr)?);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(def)
}

fn field_value(pair: Pair<'_, Rule>) -> Pair<'_, Rule> {
    pair.into_inner()
        .next()
        .expect("field value is required by grammar")
}

fn field_name<'a>(pair: &Pair<'a, Rule>) -> &'a str {
    pair.as_str()
        .split([':', '{'])
        .next()
        .expect("field begins with its name")
        .trim()
}

fn duplicate_field(pair: &Pair<'_, Rule>, field: &str) -> ParseError {
    let (line, col) = pair.line_col();
    ParseError::Syntax {
        line,
        col,
        message: format!("duplicate field {field:?}"),
    }
}

fn parse_label_group_def(pair: Pair<'_, Rule>) -> Result<DetectionLabelGroup, ParseError> {
    let (line, col) = pair.line_col();
    let mut fields = pair.into_inner();
    let name = fields.next().expect("label group name").as_str().to_owned();
    let mut kind = None;
    let mut labels = None;
    for field in fields {
        match field.as_rule() {
            Rule::label_group_kind_field if kind.is_none() => {
                kind = Some(match field_value(field).as_str() {
                    "Entity" => LabelGroupKind::Entity, // protocol-token: schema language keyword
                    // protocol-token: schema language keyword
                    "TimeExpression" => LabelGroupKind::TimeExpression,
                    // protocol-token: schema language keyword
                    "Quantity" => LabelGroupKind::Quantity,
                    // protocol-token: schema language keyword
                    "ActionState" => LabelGroupKind::ActionState,
                    // protocol-token: schema language keyword
                    "Qualifier" => LabelGroupKind::Qualifier,
                    other => unreachable!("label_group_kind produced {other:?}"),
                });
            }
            Rule::label_group_labels_field if labels.is_none() => {
                labels = Some(field.into_inner().map(parse_detection_label).collect());
            }
            _ => return Err(duplicate_field(&field, field_name(&field))),
        }
    }
    let missing = |field: &str| ParseError::MissingField {
        line,
        col,
        field: field.to_owned(),
    };
    Ok(DetectionLabelGroup {
        name,
        kind: kind.ok_or_else(|| missing("kind"))?,
        labels: labels.ok_or_else(|| missing("labels"))?,
    })
}

fn parse_detection_label(pair: Pair<'_, Rule>) -> DetectionLabelDef {
    let mut fields = pair.into_inner().peekable();
    let key = fields.next().expect("label key").as_str().to_owned();
    let agent = fields
        .next_if(|field| field.as_rule() == Rule::label_agent)
        .is_some();
    DetectionLabelDef {
        key,
        prompt: unquote_string(fields.next().expect("label prompt")),
        entity_type: fields.next().map(|target| target.as_str().to_owned()),
        agent,
    }
}

fn parse_attribute_decl(pair: Pair<'_, Rule>) -> Result<AttributeDecl, ParseError> {
    let line_col = pair.line_col();
    let mut name = String::new();
    let mut attr_type = AttrType::Text;
    let mut required = false;
    let mut unique = false;
    let mut indexed = false;
    let mut default: Option<LiteralValue> = None;

    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::identifier => name = child.as_str().to_string(),
            Rule::attr_type => attr_type = parse_attr_type(child),
            Rule::modifier => {
                for m in child.into_inner() {
                    match m.as_rule() {
                        Rule::mod_required => required = true,
                        Rule::mod_optional => required = false,
                        Rule::mod_unique => unique = true,
                        Rule::mod_indexed => indexed = true,
                        Rule::mod_default => {
                            let lit_pair = m
                                .into_inner()
                                .find(|p| p.as_rule() == Rule::literal)
                                .ok_or_else(|| ParseError::MissingField {
                                    line: line_col.0,
                                    col: line_col.1,
                                    field: "default literal".into(),
                                })?;
                            default = Some(parse_literal(lit_pair)?);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    Ok(AttributeDecl {
        name,
        attr_type,
        required,
        unique,
        indexed,
        default,
    })
}

fn parse_attr_type(pair: Pair<'_, Rule>) -> AttrType {
    let inner = pair
        .into_inner()
        .next()
        .expect("attr_type always has exactly one child");
    match inner.as_rule() {
        Rule::attr_type_simple => match inner.as_str() {
            "text" => AttrType::Text,     // protocol-token: schema language keyword
            "number" => AttrType::Number, // protocol-token: schema language keyword
            "bool" => AttrType::Bool,     // protocol-token: schema language keyword
            "date" => AttrType::Date,     // protocol-token: schema language keyword
            "timestamp" => AttrType::Timestamp, // protocol-token: schema language keyword
            other => unreachable!("attr_type_simple matched {other:?}"),
        },
        Rule::attr_type_enum => {
            let variants = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::identifier_list)
                .map(parse_identifier_list)
                .unwrap_or_default();
            AttrType::Enum { variants }
        }
        Rule::attr_type_ref => {
            let target = field_value(inner).as_str().to_owned();
            AttrType::Ref { target }
        }
        other => unreachable!("attr_type produced {other:?}"),
    }
}

fn parse_identifier_list(pair: Pair<'_, Rule>) -> Vec<String> {
    pair.into_inner()
        .filter(|p| p.as_rule() == Rule::identifier)
        .map(|p| p.as_str().to_string())
        .collect()
}

fn parse_literal(pair: Pair<'_, Rule>) -> Result<LiteralValue, ParseError> {
    let line_col = pair.line_col();
    let inner = pair
        .into_inner()
        .next()
        .expect("literal always has one child");
    match inner.as_rule() {
        Rule::string_literal => Ok(LiteralValue::Text(unquote_string(inner))),
        Rule::number_literal => parse_number_literal(inner, line_col).map(LiteralValue::Number),
        // protocol-token: schema language keyword
        Rule::bool_literal => Ok(LiteralValue::Bool(inner.as_str() == "true")),
        other => unreachable!("literal produced {other:?}"),
    }
}

fn parse_number_literal(pair: Pair<'_, Rule>, line_col: (usize, usize)) -> Result<f64, ParseError> {
    pair.as_str()
        .parse::<f64>()
        .map_err(|_| ParseError::InvalidNumber {
            line: line_col.0,
            col: line_col.1,
            value: pair.as_str().to_string(),
        })
}

// ---------------------------------------------------------------------------
// Predicate.
// ---------------------------------------------------------------------------

fn parse_predicate_def(pair: Pair<'_, Rule>) -> Result<PredicateDef, ParseError> {
    let line_col = pair.line_col();
    let mut name = String::new();
    let mut kind: Option<StatementKindAst> = None;
    let mut subject: Option<SubjectTypeDecl> = None;
    let mut object: Option<ObjectTypeDecl> = None;
    let mut stateful: Option<bool> = None;
    let mut volatile = false;
    let mut agent_holder = false;
    let mut description: Option<String> = None;
    let mut retention: Option<DurationAst> = None;
    let mut roles = Vec::new();
    let mut aliases = Vec::new();
    let mut inverse = None;
    let mut relation = None;
    let mut fact_types = Vec::new();
    let mut seen = HashSet::new();

    for child in pair.into_inner() {
        if !seen.insert(child.as_rule()) {
            return Err(duplicate_field(&child, field_name(&child)));
        }
        match child.as_rule() {
            Rule::identifier => name = child.as_str().to_string(),
            Rule::predicate_kind_field => {
                let kind_pair = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::statement_kind)
                    .expect("kind field always has statement_kind child");
                kind = Some(parse_statement_kind(kind_pair.as_str()));
            }
            Rule::predicate_subject_field => {
                let sub_pair = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::subject_type)
                    .expect("subject field always has subject_type child");
                subject = Some(parse_subject_type(sub_pair));
            }
            Rule::predicate_object_field => {
                let obj_pair = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::object_type)
                    .expect("object field always has object_type child");
                object = Some(parse_object_type(obj_pair));
            }
            Rule::predicate_stateful_field => {
                let b = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::bool_literal)
                    .expect("stateful field always has bool_literal child");
                stateful = Some(b.as_str() == "true"); // protocol-token: schema language keyword
            }
            Rule::predicate_volatile_field => {
                let b = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::bool_literal)
                    .expect("volatile field always has bool_literal child");
                volatile = b.as_str() == "true"; // protocol-token: schema language keyword
            }
            Rule::predicate_agent_holder_field => {
                let b = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::bool_literal)
                    .expect("agent_holder field always has bool_literal child");
                agent_holder = b.as_str() == "true"; // protocol-token: schema language keyword
            }
            Rule::predicate_description_field => {
                let s = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::string_literal)
                    .expect("description field always has string_literal child");
                description = Some(unquote_string(s));
            }
            Rule::predicate_retention_field => {
                let d = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::duration_literal)
                    .expect("retention field always has duration_literal child");
                retention = Some(parse_duration_literal(d)?);
            }
            Rule::predicate_roles_field => {
                roles = child
                    .into_inner()
                    .map(parse_predicate_role)
                    .collect::<Result<_, _>>()?;
            }
            Rule::predicate_aliases_field => {
                aliases = child.into_inner().map(unquote_string).collect();
            }
            Rule::predicate_inverse_field => inverse = Some(parse_predicate_inverse(child)),
            Rule::predicate_relation_field => relation = Some(parse_predicate_relation(child)),
            Rule::predicate_fact_types_field => {
                fact_types = child
                    .into_inner()
                    .map(|fact| match fact.as_str() {
                        "Event" => FactTypeAst::Event, // protocol-token: schema language keyword
                        "State" => FactTypeAst::State, // protocol-token: schema language keyword
                        // protocol-token: schema language keyword
                        "Preference" => FactTypeAst::Preference,
                        // protocol-token: schema language keyword
                        "Attribute" => FactTypeAst::Attribute,
                        // protocol-token: schema language keyword
                        "Relationship" => FactTypeAst::Relationship,
                        "Rule" => FactTypeAst::Rule, // protocol-token: schema language keyword
                        other => unreachable!("predicate_fact_type produced {other:?}"),
                    })
                    .collect();
            }
            _ => {}
        }
    }

    let kind = kind.ok_or_else(|| ParseError::MissingField {
        line: line_col.0,
        col: line_col.1,
        field: "kind".into(),
    })?;
    let object = object.ok_or_else(|| ParseError::MissingField {
        line: line_col.0,
        col: line_col.1,
        field: "object".into(),
    })?;

    Ok(PredicateDef {
        name,
        kind,
        subject,
        object,
        roles,
        aliases,
        inverse,
        relation,
        fact_types,
        stateful,
        volatile,
        agent_holder,
        description,
        retention,
    })
}

fn parse_predicate_role(pair: Pair<'_, Rule>) -> Result<PredicateRoleDef, ParseError> {
    let mut fields = pair.into_inner().peekable();
    let name = fields.next().expect("role name").as_str().to_owned();
    let multiplicity = match fields.next().expect("role multiplicity").as_str() {
        "required" => RoleMultiplicity::Required, // protocol-token: schema language keyword
        "optional" => RoleMultiplicity::Optional, // protocol-token: schema language keyword
        other => unreachable!("role_multiplicity produced {other:?}"),
    };
    let mut shapes =
        fields
            .next()
            .expect("role shape")
            .into_inner()
            .map(|atom| match atom.as_rule() {
                Rule::role_entity_shape => {
                    RoleValueShape::Entity(field_value(atom).as_str().to_owned())
                }
                Rule::role_quantity_shape => RoleValueShape::Quantity,
                Rule::attr_type => RoleValueShape::Scalar(parse_attr_type(atom)),
                other => unreachable!("role_value_atom produced {other:?}"),
            });
    let first = shapes.next().expect("role shape has at least one atom");
    let shape = match shapes.next() {
        Some(second) => RoleValueShape::Union([first, second].into_iter().chain(shapes).collect()),
        None => first,
    };
    let slot = fields
        .next_if(|field| field.as_rule() == Rule::role_slot)
        .map(|field| {
            let token = field.into_inner().nth(1).expect("slot name");
            let name = token.as_str();
            structural_slot_from_name(name).ok_or_else(|| {
                let (line, col) = token.line_col();
                ParseError::InvalidStructuralSlot {
                    line,
                    col,
                    field: "slot",
                    value: name.to_owned(),
                }
            })
        })
        .transpose()?;
    let quantity_of = if let Some(field) = fields.next() {
        if slot != Some(StructuralSlot::Quantity) {
            let (line, col) = field.line_col();
            return Err(ParseError::Syntax {
                line,
                col,
                message: "`of` requires `slot quantity`".into(),
            });
        }
        let target = field.into_inner().nth(1).expect("quantity role reference");
        Some(target.as_str().to_owned())
    } else {
        None
    };
    Ok(PredicateRoleDef {
        name,
        multiplicity,
        shape,
        slot,
        quantity_of,
    })
}

fn parse_predicate_inverse(pair: Pair<'_, Rule>) -> PredicateInverseDef {
    let mut fields = pair.into_inner();
    PredicateInverseDef {
        predicate: fields.next().expect("inverse target").as_str().to_owned(),
        roles: parse_identifier_list(fields.next().expect("inverse role order")),
    }
}

fn parse_predicate_relation(pair: Pair<'_, Rule>) -> PredicateRelationDef {
    let mut fields = pair.into_inner();
    let mut name = || {
        fields
            .next()
            .expect("relation binding field")
            .as_str()
            .to_owned()
    };
    PredicateRelationDef {
        relation_type: name(),
        from_role: name(),
        to_role: name(),
    }
}

fn parse_statement_kind(s: &str) -> StatementKindAst {
    match s {
        "Fact" => StatementKindAst::Fact, // protocol-token: schema language keyword
        "Preference" => StatementKindAst::Preference, // protocol-token: schema language keyword
        "Event" => StatementKindAst::Event, // protocol-token: schema language keyword
        "Attribute" => StatementKindAst::Attribute, // protocol-token: schema language keyword
        "Relation" => StatementKindAst::Relation, // protocol-token: schema language keyword
        "Directive" => StatementKindAst::Directive, // protocol-token: schema language keyword
        "Any" => StatementKindAst::Any,   // protocol-token: schema language keyword
        other => unreachable!("statement_kind produced {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// User-declared kind.
// ---------------------------------------------------------------------------

fn parse_kind_def(pair: Pair<'_, Rule>) -> Result<KindDef, ParseError> {
    let line_col = pair.line_col();
    let mut name = String::new();
    let mut cardinality: Option<KindCardinalityAst> = None;
    let mut temporal: Option<TemporalModelAst> = None;
    let mut object: Vec<ObjectKindAst> = Vec::new();
    let mut polarity = false;
    let mut hint: Option<String> = None;

    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::identifier => name = child.as_str().to_string(),
            Rule::kind_cardinality_field => {
                let p = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::kind_cardinality)
                    .expect("cardinality field always has a kind_cardinality child");
                cardinality = Some(match p.as_str() {
                    // protocol-token: schema language keyword
                    "single" => KindCardinalityAst::Single,
                    "set" => KindCardinalityAst::Set, // protocol-token: schema language keyword
                    other => unreachable!("kind_cardinality produced {other:?}"),
                });
            }
            Rule::kind_temporal_field => {
                let p = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::temporal_model)
                    .expect("temporal field always has a temporal_model child");
                temporal = Some(match p.as_str() {
                    "state" => TemporalModelAst::State, // protocol-token: schema language keyword
                    "event" => TemporalModelAst::Event, // protocol-token: schema language keyword
                    "none" => TemporalModelAst::None,   // protocol-token: schema language keyword
                    other => unreachable!("temporal_model produced {other:?}"),
                });
            }
            Rule::kind_object_field => {
                for ok in child.into_inner() {
                    if ok.as_rule() == Rule::object_kind_list {
                        for k in ok.into_inner() {
                            if k.as_rule() == Rule::object_kind {
                                object.push(match k.as_str() {
                                    // protocol-token: schema language keyword
                                    "entity" => ObjectKindAst::Entity,
                                    // protocol-token: schema language keyword
                                    "value" => ObjectKindAst::Value,
                                    // protocol-token: schema language keyword
                                    "time" => ObjectKindAst::Time,
                                    // protocol-token: schema language keyword
                                    "quantity" => ObjectKindAst::Quantity,
                                    // protocol-token: schema language keyword
                                    "list" => ObjectKindAst::List,
                                    other => unreachable!("object_kind produced {other:?}"),
                                });
                            }
                        }
                    }
                }
            }
            Rule::kind_polarity_field => {
                let b = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::bool_literal)
                    .expect("polarity field always has a bool_literal child");
                polarity = b.as_str() == "true"; // protocol-token: schema language keyword
            }
            Rule::kind_hint_field => {
                let s = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::string_literal)
                    .expect("hint field always has a string_literal child");
                hint = Some(unquote_string(s));
            }
            _ => {}
        }
    }

    let cardinality = cardinality.ok_or_else(|| ParseError::MissingField {
        line: line_col.0,
        col: line_col.1,
        field: "cardinality".into(),
    })?;
    let temporal = temporal.ok_or_else(|| ParseError::MissingField {
        line: line_col.0,
        col: line_col.1,
        field: "temporal".into(),
    })?;

    Ok(KindDef {
        name,
        cardinality,
        temporal,
        object,
        polarity,
        hint,
    })
}

/// `subject: Entity<T>` / `subject: Any`. Absent is handled by the caller
/// (a `None` subject means any), so this only sees an explicit declaration.
fn parse_subject_type(pair: Pair<'_, Rule>) -> SubjectTypeDecl {
    let inner = pair
        .into_inner()
        .next()
        .expect("subject_type always has one child");
    match inner.as_rule() {
        Rule::subject_type_entity => {
            let entity_type = field_value(inner).as_str().to_owned();
            SubjectTypeDecl::Entity { entity_type }
        }
        Rule::subject_type_any => SubjectTypeDecl::Any,
        other => unreachable!("subject_type produced {other:?}"),
    }
}

fn parse_object_type(pair: Pair<'_, Rule>) -> ObjectTypeDecl {
    let inner = pair
        .into_inner()
        .next()
        .expect("object_type always has one child");
    match inner.as_rule() {
        Rule::object_type_value => {
            let value_type = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::attr_type)
                .map(parse_attr_type)
                .expect("Value<...> always carries an attr_type");
            ObjectTypeDecl::Value { value_type }
        }
        Rule::object_type_entity => {
            let entity_type = field_value(inner).as_str().to_owned();
            ObjectTypeDecl::Entity { entity_type }
        }
        Rule::object_type_memory => ObjectTypeDecl::Memory,
        Rule::object_type_statement => ObjectTypeDecl::Statement,
        Rule::object_type_any => ObjectTypeDecl::Any,
        other => unreachable!("object_type produced {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Relation type.
// ---------------------------------------------------------------------------

fn parse_relation_type_def(pair: Pair<'_, Rule>) -> Result<RelationTypeDef, ParseError> {
    let line_col = pair.line_col();
    let mut def = RelationTypeDef {
        name: String::new(),
        from_type: String::new(),
        to_type: String::new(),
        cardinality: CardinalityAst::ManyToMany,
        symmetric: false,
        hierarchy: None,
        properties: Vec::new(),
        description: None,
    };
    let mut saw_cardinality = false;
    let mut saw_from = false;
    let mut saw_to = false;
    let mut seen = HashSet::new();

    for child in pair.into_inner() {
        if !seen.insert(child.as_rule()) {
            return Err(duplicate_field(&child, field_name(&child)));
        }
        match child.as_rule() {
            Rule::identifier => def.name = child.as_str().to_string(),
            Rule::relation_from_field => {
                def.from_type = field_value(child).as_str().to_owned();
                saw_from = true;
            }
            Rule::relation_to_field => {
                def.to_type = field_value(child).as_str().to_owned();
                saw_to = true;
            }
            Rule::relation_cardinality_field => {
                let card = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::cardinality)
                    .expect("cardinality field has cardinality");
                def.cardinality = parse_cardinality(card.as_str());
                saw_cardinality = true;
            }
            Rule::relation_symmetric_field => {
                let b = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::bool_literal)
                    .expect("symmetric field has bool_literal");
                def.symmetric = b.as_str() == "true"; // protocol-token: schema language keyword
            }
            Rule::relation_hierarchy_field => {
                let d = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::hierarchy_decl)
                    .expect("hierarchy field has hierarchy_decl");
                def.hierarchy = parse_hierarchy_decl(d.as_str());
            }
            Rule::relation_properties_block => {
                for attr in child.into_inner() {
                    if attr.as_rule() == Rule::attribute_decl {
                        def.properties.push(parse_attribute_decl(attr)?);
                    }
                }
            }
            Rule::relation_description_field => {
                let s = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::string_literal)
                    .expect("description field has string_literal");
                def.description = Some(unquote_string(s));
            }
            _ => {}
        }
    }

    if !saw_from {
        return Err(ParseError::MissingField {
            line: line_col.0,
            col: line_col.1,
            field: "from".into(),
        });
    }
    if !saw_to {
        return Err(ParseError::MissingField {
            line: line_col.0,
            col: line_col.1,
            field: "to".into(),
        });
    }
    // Default cardinality `many-to-many` if unspecified.
    let _ = saw_cardinality;

    Ok(def)
}

fn parse_cardinality(s: &str) -> CardinalityAst {
    match s {
        "one-to-one" => CardinalityAst::OneToOne,
        "one-to-many" => CardinalityAst::OneToMany,
        "many-to-one" => CardinalityAst::ManyToOne,
        "many-to-many" => CardinalityAst::ManyToMany,
        other => unreachable!("cardinality produced {other:?}"),
    }
}

/// `hierarchy: false` is the explicit spelling of "not a hierarchy" and
/// yields `None`. The two tiers the architecture forbids parse to `Some` so
/// the validator refuses them by name.
fn parse_hierarchy_decl(s: &str) -> Option<HierarchyTierAst> {
    match s {
        "false" => None, // protocol-token: schema language keyword
        "reported" => Some(HierarchyTierAst::Reported), // protocol-token: schema language keyword
        "observed" => Some(HierarchyTierAst::Observed), // protocol-token: schema language keyword
        "asserted" => Some(HierarchyTierAst::Asserted), // protocol-token: schema language keyword
        "curated" => Some(HierarchyTierAst::Curated), // protocol-token: schema language keyword
        other => unreachable!("hierarchy_decl produced {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Extractor.
// ---------------------------------------------------------------------------

fn parse_extractor_def(pair: Pair<'_, Rule>) -> Result<ExtractorDef, ParseError> {
    let line_col = pair.line_col();
    let mut name = String::new();
    let mut kind: Option<ExtractorKindAst> = None;
    let mut target: Option<ExtractorTarget> = None;
    let mut fields: Vec<ExtractorField> = Vec::new();

    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::identifier => name = child.as_str().to_string(),
            Rule::extractor_kind_field => {
                let k = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::extractor_kind)
                    .expect("kind field has extractor_kind");
                kind = Some(match k.as_str() {
                    // protocol-token: schema language keyword
                    "pattern" => ExtractorKindAst::Pattern,
                    // protocol-token: schema language keyword
                    "classifier" => ExtractorKindAst::Classifier,
                    "llm" => ExtractorKindAst::Llm, // protocol-token: schema language keyword
                    other => unreachable!("extractor_kind {other:?}"),
                });
            }
            Rule::extractor_target_field => {
                let t = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::target_decl)
                    .expect("target field has target_decl");
                target = Some(parse_target_decl(t));
            }
            Rule::extractor_patterns_field => {
                let patterns: Vec<String> = child
                    .into_inner()
                    .filter(|p| p.as_rule() == Rule::regex_literal)
                    .map(extract_regex_inner)
                    .collect();
                fields.push(ExtractorField::Patterns(patterns));
            }
            Rule::extractor_model_field => {
                let s = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::string_literal)
                    .expect("model field has string_literal");
                fields.push(ExtractorField::Model(unquote_string(s)));
            }
            Rule::extractor_feature_extraction_field => {
                let token = child
                    .into_inner()
                    .find(|p| matches!(p.as_rule(), Rule::kw_builtin | Rule::identifier))
                    .expect("feature_extraction field has identifier|builtin");
                fields.push(ExtractorField::FeatureExtraction(
                    token.as_str().to_string(),
                ));
            }
            Rule::extractor_prompt_field => {
                let p = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::heredoc_or_string)
                    .expect("prompt field has heredoc_or_string");
                fields.push(ExtractorField::Prompt(parse_heredoc_or_string(p)));
            }
            Rule::extractor_examples_field => {
                let arr = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::json_array)
                    .expect("examples field has json_array");
                let value = parse_json(arr)?;
                fields.push(ExtractorField::Examples(value));
            }
            Rule::extractor_schema_field => {
                let obj = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::json_object)
                    .expect("schema field has json_object");
                let value = parse_json(obj)?;
                fields.push(ExtractorField::Schema(value));
            }
            Rule::extractor_cache_field => {
                let setting = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::cache_setting)
                    .expect("cache field has cache_setting");
                fields.push(ExtractorField::Cache(match setting.as_str() {
                    "enabled" => CacheConfig::Enabled, // protocol-token: schema language keyword
                    "disabled" => CacheConfig::Disabled, // protocol-token: schema language keyword
                    other => unreachable!("cache_setting {other:?}"),
                }));
            }
            Rule::extractor_cache_ttl_field => {
                let d = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::duration_literal)
                    .expect("cache_ttl field has duration_literal");
                fields.push(ExtractorField::CacheTtl(parse_duration_literal(d)?));
            }
            Rule::extractor_confidence_field => {
                let n = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::number_literal)
                    .expect("confidence field has number_literal");
                let lc = n.line_col();
                fields.push(ExtractorField::Confidence(
                    parse_number_literal(n, lc)? as f32
                ));
            }
            Rule::extractor_confidence_threshold_field => {
                let n = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::number_literal)
                    .expect("confidence_threshold field has number_literal");
                let lc = n.line_col();
                fields.push(ExtractorField::ConfidenceThreshold(
                    parse_number_literal(n, lc)? as f32,
                ));
            }
            Rule::extractor_trigger_field => {
                let t = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::trigger_expr)
                    .expect("trigger field has trigger_expr");
                fields.push(ExtractorField::Trigger(parse_trigger_expr(t)?));
            }
            Rule::extractor_cost_budget_field => {
                let c = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::cost_expr)
                    .expect("cost_budget field has cost_expr");
                fields.push(ExtractorField::CostBudget(parse_cost_expr(c)?));
            }
            Rule::extractor_depends_on_field => {
                let list = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::identifier_list)
                    .expect("depends_on field has identifier_list");
                fields.push(ExtractorField::DependsOn(parse_identifier_list(list)));
            }
            Rule::extractor_resolver_field => {
                // Resolver clauses produce an empty configuration.
                fields.push(ExtractorField::Resolver(ResolverConfig::default()));
            }
            _ => {}
        }
    }

    let kind = kind.ok_or_else(|| ParseError::MissingField {
        line: line_col.0,
        col: line_col.1,
        field: "kind".into(),
    })?;
    let target = target.ok_or_else(|| ParseError::MissingField {
        line: line_col.0,
        col: line_col.1,
        field: "target".into(),
    })?;

    Ok(ExtractorDef {
        name,
        kind,
        target,
        fields,
    })
}

fn parse_target_decl(pair: Pair<'_, Rule>) -> ExtractorTarget {
    let inner = pair
        .into_inner()
        .next()
        .expect("target_decl always has one child");
    match inner.as_rule() {
        Rule::target_entity => {
            let entity_type = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::identifier)
                .map(|p| p.as_str().to_string())
                .unwrap_or_default();
            ExtractorTarget::Entity { entity_type }
        }
        Rule::target_statement => {
            let kind = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::statement_kind)
                .map(|p| parse_statement_kind(p.as_str()))
                .expect("statement target carries statement_kind");
            ExtractorTarget::Statement { kind }
        }
        Rule::target_relation => {
            let relation_type = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::identifier)
                .map(|p| p.as_str().to_string())
                .unwrap_or_default();
            ExtractorTarget::Relation { relation_type }
        }
        Rule::target_entity_or_statement => ExtractorTarget::EntityOrStatement,
        other => unreachable!("target_decl produced {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Triggers + conditions.
// ---------------------------------------------------------------------------

fn parse_trigger_expr(pair: Pair<'_, Rule>) -> Result<TriggerExpr, ParseError> {
    let inner = pair
        .into_inner()
        .next()
        .expect("trigger_expr has exactly one child");
    match inner.as_rule() {
        Rule::trigger_on_encode => Ok(TriggerExpr::OnEncode),
        Rule::trigger_on_demand => Ok(TriggerExpr::OnDemand),
        Rule::trigger_on_schema_change => Ok(TriggerExpr::OnSchemaChange),
        Rule::trigger_on_encode_where => {
            let cond = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::condition_expr)
                .expect("on encode where carries a condition_expr");
            if let Some(operator) = cond
                .clone()
                .into_inner()
                .flatten()
                .filter(|pair| pair.as_rule() == Rule::condition_binop)
                .nth(MAX_CONDITION_OPERATORS)
            {
                return Err(budget_error(
                    operator.line_col(),
                    "condition operators",
                    MAX_CONDITION_OPERATORS,
                ));
            }
            Ok(TriggerExpr::OnEncodeWhere(parse_condition_expr(cond)?))
        }
        Rule::trigger_periodic => {
            let s = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::string_literal)
                .expect("periodic carries string_literal");
            Ok(TriggerExpr::Periodic {
                cron: unquote_string(s),
            })
        }
        other => unreachable!("trigger_expr produced {other:?}"),
    }
}

fn parse_condition_expr(pair: Pair<'_, Rule>) -> Result<ConditionExpr, ParseError> {
    let mut iter = pair.into_inner();
    let first = iter
        .next()
        .expect("condition_expr always has at least one atom");
    let mut left = parse_condition_atom(first)?;
    while let Some(op_pair) = iter.next() {
        let op = op_pair.as_str();
        let right_pair = iter
            .next()
            .expect("condition_expr binary operator must be followed by an atom");
        let right = parse_condition_atom(right_pair)?;
        left = match op {
            // protocol-token: schema language keyword
            "and" => ConditionExpr::And(Box::new(left), Box::new(right)),
            // protocol-token: schema language keyword
            "or" => ConditionExpr::Or(Box::new(left), Box::new(right)),
            other => unreachable!("condition_binop produced {other:?}"),
        };
    }
    Ok(left)
}

fn parse_condition_atom(pair: Pair<'_, Rule>) -> Result<ConditionExpr, ParseError> {
    let inner = pair
        .into_inner()
        .next()
        .expect("condition_atom always has one child");
    match inner.as_rule() {
        Rule::condition_paren => {
            let expr = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::condition_expr)
                .expect("(expr) always wraps a condition_expr");
            parse_condition_expr(expr)
        }
        Rule::condition_matches => {
            let mut field: Vec<String> = Vec::new();
            let mut regex = String::new();
            for c in inner.into_inner() {
                match c.as_rule() {
                    Rule::field_ref => field = parse_field_ref(c),
                    Rule::regex_literal => regex = extract_regex_inner(c),
                    _ => {}
                }
            }
            Ok(ConditionExpr::Matches { field, regex })
        }
        Rule::condition_compare => {
            let mut field: Vec<String> = Vec::new();
            let mut op = ConditionOp::Eq;
            let mut value = ConditionValue::Bool(false);
            for c in inner.into_inner() {
                match c.as_rule() {
                    Rule::field_ref => field = parse_field_ref(c),
                    Rule::condition_op => op = parse_condition_op(c.as_str()),
                    Rule::condition_value => value = parse_condition_value(c)?,
                    _ => {}
                }
            }
            Ok(ConditionExpr::Atom { field, op, value })
        }
        other => unreachable!("condition_atom produced {other:?}"),
    }
}

fn parse_field_ref(pair: Pair<'_, Rule>) -> Vec<String> {
    pair.into_inner()
        .filter(|p| p.as_rule() == Rule::identifier)
        .map(|p| p.as_str().to_string())
        .collect()
}

fn parse_condition_op(s: &str) -> ConditionOp {
    match s {
        "=" => ConditionOp::Eq,
        "!=" => ConditionOp::Neq,
        "<" => ConditionOp::Lt,
        "<=" => ConditionOp::Lte,
        ">" => ConditionOp::Gt,
        ">=" => ConditionOp::Gte,
        "in" => ConditionOp::In, // protocol-token: schema language keyword
        other => unreachable!("condition_op produced {other:?}"),
    }
}

fn parse_condition_value(pair: Pair<'_, Rule>) -> Result<ConditionValue, ParseError> {
    let inner = pair
        .into_inner()
        .next()
        .expect("condition_value always has one child");
    let line_col = inner.line_col();
    match inner.as_rule() {
        Rule::condition_value_list => {
            let mut items = Vec::new();
            for c in inner.into_inner() {
                if c.as_rule() == Rule::condition_value {
                    items.push(parse_condition_value(c)?);
                }
            }
            Ok(ConditionValue::List(items))
        }
        Rule::string_literal => Ok(ConditionValue::Text(unquote_string(inner))),
        Rule::number_literal => Ok(ConditionValue::Number(parse_number_literal(
            inner, line_col,
        )?)),
        // protocol-token: schema language keyword
        Rule::bool_literal => Ok(ConditionValue::Bool(inner.as_str() == "true")),
        Rule::identifier => Ok(ConditionValue::Text(inner.as_str().to_string())),
        other => unreachable!("condition_value produced {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Literal helpers.
// ---------------------------------------------------------------------------

fn unquote_string(pair: Pair<'_, Rule>) -> String {
    // string_literal is `"` string_inner `"` — inner has the raw body
    // with escape sequences preserved. Decode the common ones.
    let inner = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::string_inner)
        .map(|p| p.as_str().to_string())
        .unwrap_or_default();
    decode_escapes(&inner)
}

fn decode_escapes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('\'') => out.push('\''),
            Some('0') => out.push('\0'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

fn parse_heredoc_or_string(pair: Pair<'_, Rule>) -> String {
    let inner = pair
        .into_inner()
        .next()
        .expect("heredoc_or_string always has one child");
    match inner.as_rule() {
        Rule::heredoc_literal => inner
            .into_inner()
            .find(|p| p.as_rule() == Rule::heredoc_inner)
            .map(|p| p.as_str().to_string())
            .unwrap_or_default(),
        Rule::string_literal => unquote_string(inner),
        other => unreachable!("heredoc_or_string produced {other:?}"),
    }
}

fn extract_regex_inner(pair: Pair<'_, Rule>) -> String {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::regex_inner)
        .map(|p| p.as_str().to_string())
        .unwrap_or_default()
}

fn parse_duration_literal(pair: Pair<'_, Rule>) -> Result<DurationAst, ParseError> {
    let line_col = pair.line_col();
    let text = pair.as_str();
    let (digits, unit) = match text.chars().last() {
        Some(c) if matches!(c, 's' | 'm' | 'h' | 'd') => (&text[..text.len() - 1], c),
        _ => {
            return Err(ParseError::InvalidDuration {
                line: line_col.0,
                col: line_col.1,
                value: text.to_string(),
            });
        }
    };
    let amount = digits
        .parse::<u64>()
        .map_err(|_| ParseError::InvalidDuration {
            line: line_col.0,
            col: line_col.1,
            value: text.to_string(),
        })?;
    let unit = match unit {
        's' => DurationUnit::Seconds,
        'm' => DurationUnit::Minutes,
        'h' => DurationUnit::Hours,
        'd' => DurationUnit::Days,
        _ => unreachable!(),
    };
    Ok(DurationAst { amount, unit })
}

fn parse_cost_expr(pair: Pair<'_, Rule>) -> Result<CostExpr, ParseError> {
    let line_col = pair.line_col();
    let mut amount = 0.0_f64;
    let mut unit = CostUnit::PerMemory;
    for c in pair.into_inner() {
        match c.as_rule() {
            Rule::cost_amount => {
                amount = c
                    .as_str()
                    .parse::<f64>()
                    .map_err(|_| ParseError::InvalidCost {
                        line: line_col.0,
                        col: line_col.1,
                        message: format!("invalid amount {:?}", c.as_str()),
                    })?;
            }
            Rule::cost_unit => {
                unit = match c.as_str() {
                    "memory" => CostUnit::PerMemory, // protocol-token: schema language keyword
                    "request" => CostUnit::PerRequest, // protocol-token: schema language keyword
                    "day" => CostUnit::PerDay,       // protocol-token: schema language keyword
                    other => unreachable!("cost_unit {other:?}"),
                };
            }
            _ => {}
        }
    }
    Ok(CostExpr { amount, unit })
}

// ---------------------------------------------------------------------------
// JSON capture.
// ---------------------------------------------------------------------------

fn parse_json(pair: Pair<'_, Rule>) -> Result<serde_json::Value, ParseError> {
    let line_col = pair.line_col();
    let raw = pair.as_str();
    serde_json::from_str(raw).map_err(|e| ParseError::InvalidJson {
        line: line_col.0,
        col: line_col.1,
        message: e.to_string(),
    })
}

// ---------------------------------------------------------------------------
// Pest error mapping.
// ---------------------------------------------------------------------------

fn map_pest_error(e: pest::error::Error<Rule>) -> ParseError {
    let (line, col) = match e.line_col {
        pest::error::LineColLocation::Pos((l, c)) => (l, c),
        pest::error::LineColLocation::Span((l, c), _) => (l, c),
    };
    ParseError::Syntax {
        line,
        col,
        message: e.variant.message().to_string(),
    }
}

// ---------------------------------------------------------------------------
// Unit tests for small grammar pieces.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn check_nesting_depth(src: &str) -> Result<usize, ParseError> {
        check_structure(src, SchemaParseLimits::default())
    }

    fn parse_ok(src: &str) -> Schema {
        parse_schema(src).expect("expected schema to parse")
    }

    #[test]
    fn empty_schema_with_namespace() {
        let s = parse_ok("namespace acme\n");
        assert_eq!(s.namespace, "acme");
        assert!(s.items.is_empty());
        assert!(s.source.is_some());
    }

    #[test]
    fn comment_only_is_ok() {
        let s = parse_ok("# this is a comment\nnamespace acme\n# trailing\n");
        assert_eq!(s.namespace, "acme");
    }

    #[test]
    fn attr_type_simple_variants() {
        let src = r#"
            namespace t
            define entity_type X {
                attributes {
                    a: text
                    b: number
                    c: bool
                    d: date
                    e: timestamp
                }
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::EntityType(e) = &s.items[0] else {
            panic!("expected EntityType")
        };
        assert_eq!(e.attributes.len(), 5);
        assert_eq!(e.attributes[0].attr_type, AttrType::Text);
        assert_eq!(e.attributes[1].attr_type, AttrType::Number);
        assert_eq!(e.attributes[2].attr_type, AttrType::Bool);
        assert_eq!(e.attributes[3].attr_type, AttrType::Date);
        assert_eq!(e.attributes[4].attr_type, AttrType::Timestamp);
    }

    #[test]
    fn attr_modifiers_compose() {
        let src = r#"
            namespace t
            define entity_type Person {
                attributes {
                    email: text required unique indexed
                    role: text optional
                    active: bool default true
                }
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::EntityType(e) = &s.items[0] else {
            panic!("entity type expected")
        };
        assert!(e.attributes[0].required);
        assert!(e.attributes[0].unique);
        assert!(e.attributes[0].indexed);
        assert!(!e.attributes[1].required);
        assert_eq!(e.attributes[2].default, Some(LiteralValue::Bool(true)));
    }

    #[test]
    fn predicate_def_round_trip() {
        let src = r#"
            namespace t
            define predicate prefers {
                kind: Preference
                object: Value<text>
                description: "user preference"
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Predicate(p) = &s.items[0] else {
            panic!("predicate expected")
        };
        assert_eq!(p.name, "prefers");
        assert_eq!(p.kind, StatementKindAst::Preference);
        assert_eq!(
            p.object,
            ObjectTypeDecl::Value {
                value_type: AttrType::Text
            }
        );
        assert_eq!(p.description.as_deref(), Some("user preference"));
        // No explicit stateful keyword → AST carries None; resolution
        // happens at intern time. Preferences accumulate as a set (a person
        // can like many things), so the kind-derived default is NOT stateful.
        assert_eq!(p.stateful, None);
        assert!(!p.resolved_stateful());
    }

    #[test]
    fn kind_def_round_trip() {
        let src = r#"
            namespace t
            define kind investment {
                cardinality: set
                temporal: event
                object: [entity, quantity]
                polarity: false
                hint: "an entity funded another, with an amount"
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Kind(k) = &s.items[0] else {
            panic!("kind expected")
        };
        assert_eq!(k.name, "investment");
        assert_eq!(k.cardinality, KindCardinalityAst::Set);
        assert_eq!(k.temporal, TemporalModelAst::Event);
        assert_eq!(
            k.object,
            vec![ObjectKindAst::Entity, ObjectKindAst::Quantity]
        );
        assert!(!k.polarity);
        assert_eq!(
            k.hint.as_deref(),
            Some("an entity funded another, with an amount")
        );
    }

    #[test]
    fn predicate_def_with_explicit_stateful_true() {
        let src = r#"
            namespace t
            define predicate works_at {
                kind: Fact
                object: Entity<Organization>
                stateful: true
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Predicate(p) = &s.items[0] else {
            panic!("predicate expected")
        };
        assert_eq!(p.kind, StatementKindAst::Fact);
        assert_eq!(p.stateful, Some(true));
        assert!(
            p.resolved_stateful(),
            "explicit stateful: true overrides Fact default"
        );
    }

    #[test]
    fn predicate_def_with_retention_ttl() {
        let src = r#"
            namespace t
            define predicate visited {
                kind: Event
                object: Entity<Place>
                retention: 90d
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Predicate(p) = &s.items[0] else {
            panic!("predicate expected")
        };
        let d = p.retention.expect("retention parsed");
        assert_eq!(d.amount, 90);
        assert_eq!(d.unit, DurationUnit::Days);
        assert_eq!(d.to_seconds(), 90 * 86_400);
    }

    #[test]
    fn predicate_def_without_retention_is_none() {
        let src = r#"
            namespace t
            define predicate works_at {
                kind: Fact
                object: Entity<Organization>
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Predicate(p) = &s.items[0] else {
            panic!("predicate expected")
        };
        assert_eq!(p.retention, None, "omitted retention defaults to None");
    }

    #[test]
    fn predicate_def_with_explicit_stateful_false_on_preference() {
        // Preference's natural default is stateful: true; an author
        // may opt out to make it cumulative.
        let src = r#"
            namespace t
            define predicate liked_song {
                kind: Preference
                object: Value<text>
                stateful: false
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Predicate(p) = &s.items[0] else {
            panic!("predicate expected")
        };
        assert_eq!(p.stateful, Some(false));
        assert!(!p.resolved_stateful());
    }

    #[test]
    fn predicate_def_fact_default_is_cumulative() {
        let src = r#"
            namespace t
            define predicate mentions {
                kind: Fact
                object: Entity<Person>
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Predicate(p) = &s.items[0] else {
            panic!("predicate expected")
        };
        assert_eq!(p.stateful, None);
        assert!(!p.resolved_stateful(), "Fact defaults to cumulative");
    }

    #[test]
    fn relation_def_with_properties() {
        let src = r#"
            namespace t
            define relation_type owns {
                from: Person
                to: Project
                cardinality: many-to-many
                properties {
                    since: date optional
                }
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::RelationType(r) = &s.items[0] else {
            panic!("relation type expected")
        };
        assert_eq!(r.from_type, "Person");
        assert_eq!(r.to_type, "Project");
        assert_eq!(r.cardinality, CardinalityAst::ManyToMany);
        assert_eq!(r.properties.len(), 1);
        assert_eq!(r.properties[0].attr_type, AttrType::Date);
    }

    #[test]
    fn extractor_pattern_with_regex() {
        let src = r#"
            namespace t
            define extractor person_mentions {
                kind: pattern
                target: entity Person
                patterns [
                    /\b([A-Z][a-z]+)\b/
                ]
                confidence: 0.7
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Extractor(e) = &s.items[0] else {
            panic!("extractor expected")
        };
        assert_eq!(e.kind, ExtractorKindAst::Pattern);
        assert!(matches!(
            e.target,
            ExtractorTarget::Entity { ref entity_type } if entity_type == "Person"
        ));
        // patterns and confidence preserved in source order.
        let has_patterns = e
            .fields
            .iter()
            .any(|f| matches!(f, ExtractorField::Patterns(p) if !p.is_empty()));
        let has_conf = e
            .fields
            .iter()
            .any(|f| matches!(f, ExtractorField::Confidence(_)));
        assert!(has_patterns);
        assert!(has_conf);
    }

    #[test]
    fn extractor_llm_heredoc_and_json() {
        let src = r#"
            namespace t
            define extractor preferences {
                kind: llm
                target: statement Preference
                prompt: """
                    Extract user preferences.
                """
                examples: [{"input": "x", "output": []}]
                schema: {"type": "object"}
                model: "claude-haiku-4-5"
                confidence_threshold: 0.8
                cache: enabled
                cache_ttl: 24h
                cost_budget: $0.10 per memory
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Extractor(e) = &s.items[0] else {
            panic!("extractor expected")
        };
        assert_eq!(e.kind, ExtractorKindAst::Llm);
        assert!(matches!(
            e.target,
            ExtractorTarget::Statement {
                kind: StatementKindAst::Preference
            }
        ));
        assert!(e.fields.iter().any(
            |f| matches!(f, ExtractorField::Prompt(p) if p.contains("Extract user preferences."))
        ));
        assert!(e
            .fields
            .iter()
            .any(|f| matches!(f, ExtractorField::Examples(_))));
        assert!(e
            .fields
            .iter()
            .any(|f| matches!(f, ExtractorField::Schema(_))));
        assert!(e.fields.iter().any(|f| matches!(f, ExtractorField::CacheTtl(d) if d.amount == 24 && d.unit == DurationUnit::Hours)));
        assert!(e.fields.iter().any(|f| matches!(f, ExtractorField::CostBudget(c) if (c.amount - 0.10).abs() < 1e-9 && c.unit == CostUnit::PerMemory)));
    }

    #[test]
    fn condition_expr_compound() {
        let src = r#"
            namespace t
            define extractor x {
                kind: classifier
                target: relation managed_by
                trigger: on encode where memory.text matches /report.*to/ and confidence >= 0.5
                model: "m"
            }
        "#;
        let s = parse_ok(src);
        let SchemaItem::Extractor(e) = &s.items[0] else {
            panic!("extractor expected")
        };
        let trigger = e
            .fields
            .iter()
            .find_map(|f| match f {
                ExtractorField::Trigger(t) => Some(t),
                _ => None,
            })
            .expect("trigger present");
        let TriggerExpr::OnEncodeWhere(expr) = trigger else {
            panic!("expected OnEncodeWhere, got {trigger:?}")
        };
        match expr {
            ConditionExpr::And(left, right) => {
                assert!(matches!(**left, ConditionExpr::Matches { .. }));
                assert!(matches!(**right, ConditionExpr::Atom { .. }));
            }
            other => panic!("expected And, got {other:?}"),
        }
    }

    #[test]
    fn syntax_error_carries_line_col() {
        let err = parse_schema("namespace -x\n").unwrap_err();
        match err {
            ParseError::Syntax { line, col, .. } => {
                assert!(line >= 1);
                assert!(col >= 1);
            }
            other => panic!("expected Syntax error, got {other:?}"),
        }
    }

    #[test]
    fn pathological_nesting_is_rejected_not_crashed() {
        // A low-privilege client could send this via SCHEMA_VALIDATE. The
        // guard must return Err rather than letting pest recurse and abort
        // the process — if this test overflowed, the test runner would crash.
        let src = "(".repeat(100_000);
        let err = parse_schema(&src).unwrap_err();
        match err {
            ParseError::BudgetExceeded { message, .. } => {
                assert!(
                    message.contains("nesting depth"),
                    "expected depth error, got {message:?}"
                );
            }
            other => panic!("expected budget depth error, got {other:?}"),
        }
    }

    #[test]
    fn nesting_guard_boundary() {
        // At the limit the guard passes; one deeper is rejected.
        assert!(check_nesting_depth(&"(".repeat(MAX_NESTING_DEPTH)).is_ok());
        let err = check_nesting_depth(&"(".repeat(MAX_NESTING_DEPTH + 1)).unwrap_err();
        assert!(matches!(err, ParseError::BudgetExceeded { .. }));
    }

    #[test]
    fn nesting_guard_ignores_brackets_in_opaque_spans() {
        // Unbalanced brackets inside strings, heredocs, regex literals, and
        // comments are opaque to the recursive rules and must not accumulate
        // depth (else legitimate documents would be falsely rejected).
        let big = "(".repeat(1000);
        assert!(check_nesting_depth(&format!("\"{big}\"")).is_ok());
        assert!(check_nesting_depth(&format!("\"\"\"{big}\"\"\"")).is_ok());
        assert!(check_nesting_depth(&format!("/{big}/")).is_ok());
        assert!(check_nesting_depth(&format!("# {big}\n")).is_ok());
    }

    #[test]
    fn legit_nested_condition_still_parses() {
        // A few levels of real parens in a where-clause must parse fine.
        let src = r#"
            namespace t
            define extractor x {
                kind: classifier
                target: relation managed_by
                trigger: on encode where ((memory.text matches /a/) and (confidence >= 0.5))
                model: "m"
            }
        "#;
        let s = parse_ok(src);
        assert_eq!(s.items.len(), 1);
    }

    #[test]
    fn json_body_slash_prefixed_nesting_is_rejected() {
        // The `/{{{...` bypass: a lone `/` in JSON-value position must not
        // hide unbounded `{` from the depth cap. Before the fix the scanner
        // entered regex-skip on the `/` and consumed every brace to EOF,
        // returning Ok and letting pest recurse one frame per `{` until the
        // stack overflowed. A few hundred braces is enough to prove the guard
        // now rejects rather than accepts.
        let mut src = String::from("namespace t\ndefine extractor x { schema: {/");
        src.push_str(&"{".repeat(300));
        let err = parse_schema(&src).unwrap_err();
        match err {
            ParseError::BudgetExceeded { message, .. } => {
                assert!(
                    message.contains("nesting depth"),
                    "expected depth error, got {message:?}"
                );
            }
            other => panic!("expected budget depth error, got {other:?}"),
        }
    }

    #[test]
    fn slash_terminated_by_newline_still_counts_following_braces() {
        // A `/` that never closes before the newline is not a regex; braces
        // after it are real nesting and must count toward the cap.
        let mut src = String::from("/\n");
        src.push_str(&"(".repeat(MAX_NESTING_DEPTH + 1));
        let err = check_nesting_depth(&src).unwrap_err();
        assert!(matches!(err, ParseError::BudgetExceeded { .. }));
    }

    #[test]
    fn closed_regex_with_many_brackets_is_skipped() {
        // A genuine single-line regex literal is atomic to pest; its brackets
        // (even 1000 of them, closed by `/`) must not accumulate depth.
        let big = "{".repeat(1000);
        assert!(check_nesting_depth(&format!("/{big}/")).is_ok());
        let parens = "(".repeat(1000);
        assert!(check_nesting_depth(&format!("/{parens}/")).is_ok());
    }

    #[test]
    fn regex_with_braces_in_where_still_parses() {
        // A regex quantifier `{2,4}` in a trigger where-clause is a legit
        // literal and must not be false-rejected by the depth guard.
        let src = r#"
            namespace t
            define extractor x {
                kind: classifier
                target: relation managed_by
                trigger: on encode where memory.text matches /[A-Z]{2,4}/
                model: "m"
            }
        "#;
        let s = parse_ok(src);
        assert_eq!(s.items.len(), 1);
    }

    #[test]
    fn regex_pattern_with_literal_braces_parses() {
        // A pattern matching literal braces `/\{[a-z]+\}/` must parse — the
        // regex is atomic and its brackets do not count against the cap.
        let src = r#"
            namespace t
            define extractor x {
                kind: pattern
                target: entity Person
                patterns [ /\{[a-z]+\}/ ]
                confidence: 0.7
            }
        "#;
        let s = parse_ok(src);
        assert_eq!(s.items.len(), 1);
    }

    #[test]
    fn duration_units_round_trip() {
        for (raw, unit) in [
            ("10s", DurationUnit::Seconds),
            ("3m", DurationUnit::Minutes),
            ("24h", DurationUnit::Hours),
            ("7d", DurationUnit::Days),
        ] {
            let src = format!(
                "namespace t\ndefine extractor x {{ kind: llm target: statement Fact cache_ttl: {raw} }}\n"
            );
            let s = parse_ok(&src);
            let SchemaItem::Extractor(e) = &s.items[0] else {
                panic!("extractor expected for {raw}")
            };
            let d = e
                .fields
                .iter()
                .find_map(|f| match f {
                    ExtractorField::CacheTtl(d) => Some(d),
                    _ => None,
                })
                .expect("cache_ttl present");
            assert_eq!(d.unit, unit);
        }
    }

    // ── predicate subject domain ────────────────────────────────────────

    fn only_predicate(src: &str) -> PredicateDef {
        let schema = parse_schema(src).expect("parse");
        schema
            .items
            .iter()
            .find_map(|i| match i {
                SchemaItem::Predicate(p) => Some(p.clone()),
                _ => None,
            })
            .expect("a predicate")
    }

    #[test]
    fn subject_entity_narrows_the_predicate_to_one_type() {
        let p = only_predicate(
            "namespace m
             define entity_type Builder { attributes {} }
             define predicate prefers_fidelity {
                 kind: Preference
                 subject: Entity<Builder>
                 object: Value<text>
             }",
        );
        assert_eq!(
            p.subject,
            Some(SubjectTypeDecl::Entity {
                entity_type: "Builder".into()
            })
        );
    }

    #[test]
    fn an_omitted_subject_is_none_not_any() {
        // `None` and `Any` both mean "any subject", but they must stay
        // distinguishable: `None` is a schema that predates the field,
        // `Any` is an author who considered it and declined. Collapsing
        // them would erase that, and `skip_serializing_if` would start
        // emitting a field the author never wrote.
        let p = only_predicate(
            "namespace m
             define predicate clone_status { kind: Fact object: Value<text> }",
        );
        assert_eq!(p.subject, None);
    }

    #[test]
    fn subject_any_is_parsed_explicitly() {
        let p = only_predicate(
            "namespace m
             define predicate clone_status {
                 kind: Fact
                 subject: Any
                 object: Value<text>
             }",
        );
        assert_eq!(p.subject, Some(SubjectTypeDecl::Any));
    }

    #[test]
    fn subject_and_object_are_independent() {
        // The bug this field fixes: a predicate could pin its object and
        // never its subject. Both must be expressible at once.
        let p = only_predicate(
            "namespace m
             define entity_type Builder { attributes {} }
             define entity_type CloneEnv { attributes {} }
             define predicate requested {
                 kind: Fact
                 subject: Entity<Builder>
                 object: Entity<CloneEnv>
             }",
        );
        assert_eq!(
            p.subject,
            Some(SubjectTypeDecl::Entity {
                entity_type: "Builder".into()
            })
        );
        assert_eq!(
            p.object,
            ObjectTypeDecl::Entity {
                entity_type: "CloneEnv".into()
            }
        );
    }

    #[test]
    fn field_order_does_not_matter() {
        let p = only_predicate(
            "namespace m
             define entity_type Builder { attributes {} }
             define predicate prefers_fidelity {
                 object: Value<text>
                 subject: Entity<Builder>
                 kind: Preference
             }",
        );
        assert_eq!(
            p.subject,
            Some(SubjectTypeDecl::Entity {
                entity_type: "Builder".into()
            })
        );
    }

    // ── enum-valued predicate objects ───────────────────────────────────

    #[test]
    fn a_predicate_object_may_declare_a_closed_variant_set() {
        // `clone_status` is a lifecycle, not free text. The DSL already had
        // `enum [...]` for entity attributes and `object: Value<attr_type>`
        // accepts the same grammar, so this parses — what was missing was
        // the store honouring it.
        let p = only_predicate(
            "namespace m
             define predicate clone_status {
                 kind: Fact
                 object: Value<enum [draft, building, ready, failed, archived]>
             }",
        );
        match p.object {
            ObjectTypeDecl::Value {
                value_type: AttrType::Enum { variants },
            } => assert_eq!(
                variants,
                vec!["draft", "building", "ready", "failed", "archived"]
            ),
            other => panic!("expected an enum-valued object, got {other:?}"),
        }
    }

    #[test]
    fn an_enum_object_coexists_with_a_subject_domain() {
        // The two narrowings are independent and must compose: this is the
        // shape the mirror schema wants for `clone_status`.
        let p = only_predicate(
            "namespace m
             define entity_type CloneEnv { attributes {} }
             define predicate clone_status {
                 kind: Fact
                 subject: Entity<CloneEnv>
                 object: Value<enum [draft, ready]>
             }",
        );
        assert_eq!(
            p.subject,
            Some(SubjectTypeDecl::Entity {
                entity_type: "CloneEnv".into()
            })
        );
        assert!(matches!(
            p.object,
            ObjectTypeDecl::Value {
                value_type: AttrType::Enum { .. }
            }
        ));
    }

    #[test]
    fn a_single_variant_enum_is_still_an_enum() {
        // Degenerate but legal: a one-value vocabulary pins the object to a
        // constant, and must not silently parse as plain text.
        let p = only_predicate(
            "namespace m
             define predicate pinned { kind: Fact object: Value<enum [only]> }",
        );
        assert!(matches!(
            p.object,
            ObjectTypeDecl::Value {
                value_type: AttrType::Enum { .. }
            }
        ));
    }
}
