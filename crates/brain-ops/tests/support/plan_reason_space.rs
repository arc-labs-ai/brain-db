use std::sync::{atomic::Ordering, Arc};

use brain_core::{MemoryId, MemoryKind, SessionId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::InMemoryEntityKeys;
use brain_ops::OpsContext;

use super::published_space::{GenerationRetriever, MemorySeed, PublishedSpace, NAMESPACE_NAME};

const SPACE_NAME: &str = "reasoning";
pub const CUE: &str = "release";
pub const VECTOR: [f32; VECTOR_DIM] = [0.25; VECTOR_DIM];

pub struct PlanReasonSpace {
    anchor: MemoryId,
    evidence: MemoryId,
    sibling: MemoryId,
    missing_frame: MemoryId,
    control: MemoryId,
    semantic: Arc<GenerationRetriever>,
    published: PublishedSpace,
}

impl PlanReasonSpace {
    pub fn new(embedder: Arc<dyn Dispatcher>) -> Self {
        let published = PublishedSpace::new(embedder, &[SPACE_NAME, "sibling"]);
        let reasoning = published.space(SPACE_NAME);
        let sibling_space = published.space("sibling");
        let seed = MemorySeed {
            text: CUE,
            kind: MemoryKind::Episodic,
            session: SessionId(1),
            vector: Some(&VECTOR),
            subject_keyed: false,
            file_text: true,
        };
        let anchor = published.seed_record(reasoning, MemorySeed { ..seed });
        let evidence = published.seed_record(
            reasoning,
            MemorySeed {
                subject_keyed: true,
                file_text: false,
                ..seed
            },
        );
        let row_only = || MemorySeed {
            vector: None,
            file_text: false,
            ..seed
        };
        let missing_frame = published.seed_record(reasoning, row_only());
        let sibling = published.seed_record(sibling_space, row_only());
        let control = published.seed_namespace_control(reasoning, seed);
        let semantic = published.semantic(reasoning);
        Self {
            anchor,
            evidence,
            sibling,
            missing_frame,
            control,
            semantic,
            published,
        }
    }

    pub fn context(&self) -> &OpsContext {
        self.published.context()
    }

    pub fn space(&self) -> &PublishedSpace {
        &self.published
    }

    pub fn anchor(&self) -> MemoryId {
        self.anchor
    }

    pub fn evidence(&self) -> MemoryId {
        self.evidence
    }

    pub fn sibling(&self) -> MemoryId {
        self.sibling
    }

    pub fn missing_frame(&self) -> MemoryId {
        self.missing_frame
    }

    pub fn control(&self) -> MemoryId {
        self.control
    }

    pub fn searches(&self) -> usize {
        self.semantic.searches.load(Ordering::Relaxed)
    }

    pub fn erase_evidence_key(&self) {
        self.published
            .erase_subject_key(self.published.space(SPACE_NAME), self.evidence);
    }
}
