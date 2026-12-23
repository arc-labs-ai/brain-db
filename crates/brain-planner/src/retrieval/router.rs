//! The retriever lanes a recall hit's fusion votes come from.

/// A retrieval lane. Each fused hit records one contribution per lane that
/// ranked it, and the wire reports the lane by this discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Retriever {
    Semantic,
    Lexical,
    Graph,
    Statement,
}
