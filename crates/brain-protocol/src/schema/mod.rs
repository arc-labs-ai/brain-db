//! Schema declarations, bounded parsing, validation and rendering.

pub mod ast;
pub mod locate;
pub mod ops;
mod parse_error;
mod parser;
pub mod render;
pub mod validator;

pub use ast::{
    AttrType, AttributeDecl, CacheConfig, CardinalityAst, ConditionExpr, ConditionOp,
    ConditionValue, CostExpr, CostUnit, DetectionLabelDef, DetectionLabelGroup, DurationAst,
    DurationUnit, EntityTypeDef, ExtractorDef, ExtractorField, ExtractorKindAst, ExtractorTarget,
    FactTypeAst, HierarchyTierAst, KindCardinalityAst, KindDef, LabelGroupKind, LiteralValue,
    ObjectKindAst, ObjectTypeDecl, PredicateDef, PredicateInverseDef, PredicateRelationDef,
    PredicateRoleDef, RelationTypeDef, ResolverConfig, RoleMultiplicity, RoleValueShape, Schema,
    SchemaItem, StatementKindAst, SubjectTypeDecl, TemporalModelAst, TriggerExpr,
};
pub use locate::{locate_spans, validate_located, validate_located_with};
pub use parse_error::ParseError;
pub use parser::{
    parse_schema, parse_schema_with_limits, schema_declaration_bytes, SchemaParseLimits,
};
pub use render::{render_schema, render_schema_verified};
pub use validator::{
    validate, validate_namespace, validate_system_schema, validate_with, DeclaredContext,
    SourceSpan, ValidatedSchema, ValidationError, ValidationErrorCode, ValidationErrors,
};
