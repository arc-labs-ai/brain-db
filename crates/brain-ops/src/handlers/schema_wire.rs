//! Schema mutations and dry runs report rejections in `validation_errors`.

use brain_protocol::schema::{ParseError, ValidationError};
use brain_protocol::SchemaValidationErrorWire;

/// A parse failure, located at the token that caused it.
#[must_use]
pub fn parse_error(e: &ParseError) -> SchemaValidationErrorWire {
    e.into()
}

/// A validation failure with a span when its source position is known.
#[must_use]
pub fn validation_error(e: &ValidationError) -> SchemaValidationErrorWire {
    e.into()
}

/// A bounded batch of validation failures in validator order.
#[must_use]
pub fn validation_errors<'a>(
    errs: impl IntoIterator<Item = &'a ValidationError>,
) -> Vec<SchemaValidationErrorWire> {
    SchemaValidationErrorWire::from_validation_errors(errs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_protocol::schema::{SourceSpan, ValidationErrorCode};

    #[test]
    fn a_parse_error_carries_the_position_it_failed_at() {
        let wire = parse_error(&ParseError::Syntax {
            line: 7,
            col: 3,
            message: "boom".into(),
        });
        assert_eq!(wire.code, "Syntax");
        assert_eq!((wire.line, wire.column), (7, 3));
        assert_eq!(wire.severity, 2);
    }

    #[test]
    fn a_validation_error_carries_its_span_when_the_document_had_one() {
        let wire = validation_error(&ValidationError {
            code: ValidationErrorCode::DuplicateDefinition,
            message: "dup".into(),
            source_span: Some(SourceSpan {
                line: 4,
                column: 5,
                length: 6,
            }),
        });
        assert_eq!(wire.code, "DuplicateDefinition");
        assert_eq!((wire.line, wire.column, wire.length), (4, 5, 6));
    }

    #[test]
    fn an_unlocated_validation_error_reports_zeroes_not_a_guess() {
        // A document narrowed by SCHEMA_DROP has no source text to point
        // into, so this is "unlocated" rather than "at the start of the file"
        // — the zeroes are the honest answer, not a default.
        let wire = validation_error(&ValidationError {
            code: ValidationErrorCode::NamespaceMissing,
            message: "missing".into(),
            source_span: None,
        });
        assert_eq!((wire.line, wire.column, wire.length), (0, 0, 0));
    }

    #[test]
    fn a_batch_projects_every_error() {
        let errs = [
            ValidationError {
                code: ValidationErrorCode::NamespaceMissing,
                message: "a".into(),
                source_span: None,
            },
            ValidationError {
                code: ValidationErrorCode::DuplicateDefinition,
                message: "b".into(),
                source_span: None,
            },
        ];
        let wire = validation_errors(errs.iter());
        assert_eq!(wire.len(), 2);
        assert_eq!(wire[1].message, "b");
    }
}
