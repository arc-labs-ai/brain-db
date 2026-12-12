use std::sync::{atomic::Ordering, Arc};

use brain_core::{MemoryId, MemoryKind, SessionId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_ops::OpsContext;

use super::published_space::{GenerationRetriever, MemorySeed, PublishedSpace};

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
        let published = PublishedSpace::for_reasoning(embedder, &[SPACE_NAME, "sibling"]);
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
        let evidence = published.seed_record_with_model(
            reasoning,
            MemorySeed {
                subject_keyed: true,
                file_text: false,
                ..seed
            },
            [0xf1; 16],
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

    pub async fn reason(
        &self,
        request: brain_protocol::envelope::request::ReasonRequest,
        ctx: &OpsContext,
    ) -> Result<Vec<brain_protocol::envelope::response::ReasonResponseFrame>, brain_ops::OpError>
    {
        use std::time::{Duration, Instant};

        use brain_ops::handlers::reason::PreparedReason;
        use brain_planner::executor::QueryDeadline;
        use tracing::Span;

        let deadline_at =
            Instant::now() + Duration::from_millis(request.budget_wall_time_ms.into());
        let space = self.published.space(SPACE_NAME);
        let caller = self.published.caller(space, u32::MAX);
        let reader = match request.txn_id {
            Some(id) => ctx
                .transaction_space_reader(id)?
                .ok_or(brain_ops::OpError::TxnNotFound)?,
            None => self.published.read(space),
        }
        .clone();
        let prepared = PreparedReason::prepare(&request, &caller, ctx, deadline_at).await?;
        let keys = self.published.read_keys(space).clone();
        let deadline = QueryDeadline::new(deadline_at, Arc::default());
        let span = Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| prepared.execute(&reader, &keys, None, &deadline))
            })
            .await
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
