//! Independently sealed write artifacts keyed by memory and section. The
//! embedding is hydrated from its frame and is never stored here.

use brain_core::{MemoryId, StatementId};
use brain_protocol::envelope::response::{
    EncodeStageGraph, EncodeStageKeywordField, EncodeStageRecord,
};
use redb::TableDefinition;

use super::memory_payload::MemoryPayload;

/// A byte range in the original UTF-8 turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "SourceSpanBounds")]
pub struct SourceSpan {
    start: u32,
    end: u32,
}

impl SourceSpan {
    pub fn new(start: u32, end: u32) -> Result<Self, InvertedSourceSpan> {
        if start > end {
            return Err(InvertedSourceSpan { start, end });
        }
        Ok(Self { start, end })
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    pub fn byte_range(self) -> std::ops::Range<u32> {
        self.start..self.end
    }

    pub fn text(self, turn: &str) -> Option<&str> {
        (self.start < self.end)
            .then(|| turn.get(self.start as usize..self.end as usize))
            .flatten()
    }
}

#[derive(serde::Deserialize)]
struct SourceSpanBounds {
    start: u32,
    end: u32,
}

impl TryFrom<SourceSpanBounds> for SourceSpan {
    type Error = InvertedSourceSpan;

    fn try_from(bounds: SourceSpanBounds) -> Result<Self, Self::Error> {
        Self::new(bounds.start, bounds.end)
    }
}

#[derive(Debug, thiserror::Error)]
#[error("source span starts at {start} after its end at {end}")]
pub struct InvertedSourceSpan {
    start: u32,
    end: u32,
}

/// Memory id (16 bytes) followed by the section discriminant.
pub const ARTIFACT_SECTIONS_TABLE: TableDefinition<'static, [u8; 17], MemoryPayload> =
    TableDefinition::new("memory_artifact_sections");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ArtifactSection {
    Record = 0,
    Keywords = 1,
    Graph = 2,
    Questions = 3,
}

impl ArtifactSection {
    pub const ALL: [Self; 4] = [Self::Record, Self::Keywords, Self::Graph, Self::Questions];

    pub fn key(self, id: MemoryId) -> [u8; 17] {
        let mut key = [0; 17];
        key[..16].copy_from_slice(&id.to_be_bytes());
        key[16] = self as u8;
        key
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub enum ArtifactSectionData {
    Record(Option<EncodeStageRecord>),
    Keywords(Vec<EncodeStageKeywordField>),
    Graph(Option<EncodeStageGraph>),
    Questions(Vec<ArtifactQuestion>),
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactQuestion {
    pub ordinal: u32,
    pub text: String,
    pub source: ArtifactQuestionSource,
    pub answer: Option<ArtifactQuestionAnswer>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactQuestionAnswer {
    span: SourceSpan,
    statement_id: StatementId,
}

impl ArtifactQuestionAnswer {
    pub fn new(span: SourceSpan, statement_id: StatementId) -> Self {
        Self { span, statement_id }
    }

    pub fn span(self) -> SourceSpan {
        self.span
    }

    pub fn statement_id(self) -> StatementId {
        self.statement_id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactQuestionSource {
    Hyde,
    Turn,
    Templated,
}

impl ArtifactSectionData {
    pub const fn section(&self) -> ArtifactSection {
        match self {
            Self::Record(_) => ArtifactSection::Record,
            Self::Keywords(_) => ArtifactSection::Keywords,
            Self::Graph(_) => ArtifactSection::Graph,
            Self::Questions(_) => ArtifactSection::Questions,
        }
    }

    pub fn into_page(mut self, limit: usize) -> ArtifactSectionPage {
        let total = match &mut self {
            Self::Record(record) => {
                let total = usize::from(record.is_some());
                if limit == 0 {
                    *record = None;
                }
                total
            }
            Self::Keywords(fields) => {
                let total = fields.iter().map(|field| field.terms.len()).sum();
                let mut remaining = limit;
                fields.retain_mut(|field| {
                    field.terms.truncate(remaining);
                    remaining -= field.terms.len();
                    !field.terms.is_empty()
                });
                total
            }
            Self::Graph(graph) => graph.as_mut().map_or(0, |graph| {
                let total = graph.nodes.len() + graph.edges.len();
                graph.nodes.truncate(limit);
                graph.edges.truncate(limit - graph.nodes.len());
                total
            }),
            Self::Questions(questions) => {
                let total = questions.len();
                questions.truncate(limit);
                total
            }
        };
        ArtifactSectionPage { data: self, total }
    }
}

#[derive(Debug)]
pub struct ArtifactSectionPage {
    pub data: ArtifactSectionData,
    pub total: usize,
}
