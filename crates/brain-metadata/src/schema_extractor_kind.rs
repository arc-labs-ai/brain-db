//! The stored extractor kind a schema document's extractor declaration names.

use brain_core::ExtractorKind;
use brain_protocol::schema::ExtractorKindAst;

/// The extractor kind stored for a declaration of kind `k`.
pub fn extractor_kind(k: ExtractorKindAst) -> ExtractorKind {
    match k {
        ExtractorKindAst::Pattern => ExtractorKind::Pattern,
        ExtractorKindAst::Classifier => ExtractorKind::Classifier,
        ExtractorKindAst::Llm => ExtractorKind::Llm,
    }
}
