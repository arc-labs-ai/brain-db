//! The space consolidation worker's port onto the shard's space operations.
//!
//! Every call names one (namespace, space). Plans are read from the space's
//! published generation. A cluster's summary is written through the
//! namespace's own LLM credential and embedded on the namespace's embedding
//! credential, both off the space's write lane; the commit is then one record
//! on the lane. The shard makes a cluster's summary once and reuses it
//! until the cluster is known gone or the summary ages out of the bounded FIFO.
//! A namespace with no LLM or embedding credential answers
//! `NoCredential`. That answer, a summary that fails and an embedding that
//! fails each commit nothing, so the cluster's memories stay queued and the
//! space's hint stays set. A failed summary or embedding answers its typed
//! [`ConsolidationFailure`]; no provider text is carried.
//!
//! The summary request asks for nothing a model may refuse: the provider's
//! default temperature and reasoning effort, free text, and an output budget
//! that leaves room for reasoning. A reply cut off at that budget is not a
//! summary and is refused as `Truncated`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use brain_core::provider_status::ProviderRefusal;
use brain_core::{MemoryId, RequestId};
use brain_llm::types::SystemBlock;
use brain_llm::{CredentialOutcome, LlmCredentialResolver, LlmError, LlmRequest};
use brain_ops::{OpError, OpsContext, RealWriterHandle};
use brain_workers::workers::space_consolidation::{
    CommitFuture, ConsolidationApplied, ConsolidationCluster, ConsolidationCommit as PlannedCommit,
    ConsolidationCommitError, ConsolidationFailure, ConsolidationGraph, SpaceConsolidationPort,
    CONSOLIDATIONS_PER_CYCLE, SPACE_CONSOLIDATION_TARGETS_PER_CYCLE,
};
use brain_workers::workers::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};

use super::space_operations::{ConsolidatedSummary, ConsolidationCommit, SpaceOperations};
use crate::consolidation_prompt::build_consolidation_prompt;

/// The most output tokens a summary request may spend, reasoning included.
const SUMMARY_MAX_TOKENS: u32 = 4096;

/// How long one summary request may take.
const SUMMARY_TIMEOUT: Duration = Duration::from_secs(30);

/// Writes a cluster's summary through the namespace's own LLM credential,
/// the one its extraction is billed to.
pub struct ClusterSummarizer {
    resolver: Arc<dyn LlmCredentialResolver>,
}

impl ClusterSummarizer {
    pub fn new(resolver: Arc<dyn LlmCredentialResolver>) -> Self {
        Self { resolver }
    }

    /// One paragraph summarising `texts`, billed to `namespace`.
    ///
    /// # Errors
    /// `NoCredential` when the namespace has no LLM credential, `Unavailable`
    /// when its credential cannot be read now, and the typed
    /// [`ConsolidationFailure`] when the provider fails, cuts the reply off
    /// at its output budget or answers no text.
    pub async fn summarize(
        &self,
        namespace: &str,
        texts: &[String],
    ) -> Result<String, ConsolidationCommitError> {
        let credential = match self.resolver.client_for(namespace, None).await {
            CredentialOutcome::Ready(credential) => credential,
            CredentialOutcome::Missing => {
                return Err(SpaceDerivationPortError::NoCredential(
                    self.resolver.missing_reason(namespace),
                )
                .into())
            }
            CredentialOutcome::Unavailable => {
                return Err(SpaceDerivationPortError::Unavailable(
                    "the namespace's LLM credential cannot be read now".into(),
                )
                .into())
            }
        };
        let memories: Vec<&str> = texts.iter().map(String::as_str).collect();
        let (system, user) = build_consolidation_prompt(&memories);
        let mut request = LlmRequest::new(credential.client.model(), user);
        request.system_blocks.push(SystemBlock::cached(system));
        request.max_tokens = SUMMARY_MAX_TOKENS;
        request.timeout = SUMMARY_TIMEOUT;
        let response = credential
            .client
            .complete(request)
            .await
            .map_err(|error| ConsolidationCommitError::Summary(summary_failure(&error)))?;
        if response.truncated {
            return Err(ConsolidationCommitError::Summary(
                ConsolidationFailure::Truncated,
            ));
        }
        let summary = response.content.trim();
        if summary.is_empty() {
            return Err(ConsolidationCommitError::Summary(
                ConsolidationFailure::EmptyReply,
            ));
        }
        Ok(summary.to_owned())
    }
}

/// The reason a summary request failed with `error`.
fn summary_failure(error: &LlmError) -> ConsolidationFailure {
    match error {
        LlmError::BudgetExhausted { .. } => ConsolidationFailure::Truncated,
        LlmError::EmptyContent { billed, .. } if billed.truncated => {
            ConsolidationFailure::Truncated
        }
        LlmError::EmptyContent { .. } | LlmError::Refused { .. } | LlmError::PausedTurn { .. } => {
            ConsolidationFailure::EmptyReply
        }
        LlmError::RateLimit { .. } | LlmError::Overloaded { .. } | LlmError::QuotaExhausted => {
            ConsolidationFailure::ProviderThrottled
        }
        LlmError::Auth { .. } => ConsolidationFailure::CredentialRejected,
        LlmError::ProviderError { status, .. }
            if ProviderRefusal::of(*status) == Some(ProviderRefusal::Transient) =>
        {
            ConsolidationFailure::ProviderUnavailable
        }
        LlmError::ProviderError { .. }
        | LlmError::InvalidRequest { .. }
        | LlmError::SchemaTooLarge { .. }
        | LlmError::EgressRefused { .. } => ConsolidationFailure::ProviderRejected,
        LlmError::OutputDecodeFailed { .. } | LlmError::ValidationFailed { .. } => {
            ConsolidationFailure::MalformedReply
        }
        LlmError::StreamInterrupted
        | LlmError::Transport { .. }
        | LlmError::ProviderRuntimeUnavailable
        | LlmError::RequestTaskFailed { .. }
        | LlmError::Timeout => ConsolidationFailure::ProviderUnavailable,
    }
}

const MADE_SUMMARIES_CAPACITY: usize =
    CONSOLIDATIONS_PER_CYCLE * SPACE_CONSOLIDATION_TARGETS_PER_CYCLE;

/// Summaries this shard made for clusters not yet known to be gone, so it can
/// reuse each summary while it is retained.
#[derive(Default)]
struct MadeSummaries {
    entries: VecDeque<(RequestId, ConsolidatedSummary)>,
}

impl MadeSummaries {
    fn get(&self, request: RequestId) -> Option<ConsolidatedSummary> {
        self.entries
            .iter()
            .find(|(id, _)| *id == request)
            .map(|(_, summary)| summary.clone())
    }

    fn keep(&mut self, request: RequestId, summary: ConsolidatedSummary) {
        self.forget(request);
        self.entries.push_back((request, summary));
        if self.entries.len() > MADE_SUMMARIES_CAPACITY {
            self.entries.pop_front();
        }
    }

    fn forget(&mut self, request: RequestId) {
        self.entries.retain(|(id, _)| *id != request);
    }
}

/// The consolidation worker's port onto this shard's spaces. Consolidated
/// memories take their slots from `writer`.
pub struct SpaceConsolidationAdapter {
    owner: Arc<SpaceOperations>,
    ops: Rc<OpsContext>,
    summarizer: ClusterSummarizer,
    writer: Arc<RealWriterHandle>,
    made: RefCell<MadeSummaries>,
}

impl SpaceConsolidationAdapter {
    pub fn new(
        owner: Arc<SpaceOperations>,
        ops: Rc<OpsContext>,
        summarizer: ClusterSummarizer,
        writer: Arc<RealWriterHandle>,
    ) -> Self {
        Self {
            owner,
            ops,
            summarizer,
            writer,
            made: RefCell::default(),
        }
    }

    /// Summarise and embed the cluster off the lane, then commit it. A
    /// cluster with a source that is no longer an active memory settles its
    /// memories with no summary and answers `Stale`.
    async fn consolidate(
        &self,
        target: SpaceDerivationTarget,
        cluster: ConsolidationCluster,
        also_settles: Vec<MemoryId>,
    ) -> Result<ConsolidationApplied, ConsolidationCommitError> {
        let request = cluster.request_id();
        let sources = cluster.sources().to_vec();
        let (namespace, texts) = Arc::clone(&self.owner)
            .consolidation_texts(target, sources.clone())
            .await?;
        let Some(sources_read) = texts else {
            self.made.borrow_mut().forget(request);
            let mut memories = sources;
            memories.extend(also_settles);
            Arc::clone(&self.owner)
                .commit_consolidation(target, ConsolidationCommit::Settle { memories })
                .await?;
            return Ok(ConsolidationApplied::Stale);
        };
        let kept = self.made.borrow().get(request);
        let summary = match kept {
            Some(kept) => kept,
            None => {
                let text = self
                    .summarizer
                    .summarize(&namespace, &sources_read.texts)
                    .await?;
                let summary = self.embed(&namespace, target, text).await?;
                self.made.borrow_mut().keep(request, summary.clone());
                summary
            }
        }
        .said_at(sources_read.said_at);
        let applied = Arc::clone(&self.owner)
            .commit_consolidation(
                target,
                ConsolidationCommit::Consolidate {
                    request_id: request,
                    sources,
                    also_settles,
                    summary,
                    writer: Arc::clone(&self.writer),
                },
            )
            .await;
        if matches!(applied, Ok(ConsolidationApplied::Stale)) {
            self.made.borrow_mut().forget(request);
        }
        Ok(applied?)
    }

    /// The summary with its embedding, made on the namespace's embedding
    /// credential for the target space.
    async fn embed(
        &self,
        namespace: &str,
        target: SpaceDerivationTarget,
        text: String,
    ) -> Result<ConsolidatedSummary, ConsolidationCommitError> {
        let embedder = brain_ops::handlers::embed_credential::embedder_for(
            &self.ops,
            namespace,
            target.space().into(),
            brain_ops::handlers::embed_credential::EmbedUse::Write,
        )
        .await
        .map_err(|error| match error {
            OpError::LlmCredentialMissing { detail, .. } => {
                SpaceDerivationPortError::NoCredential(detail).into()
            }
            _ => ConsolidationCommitError::Summary(ConsolidationFailure::Embedding),
        })?;
        let vector = brain_ops::embedding::embed_reactor_safe(&embedder, &text)
            .await
            .map_err(|_| ConsolidationCommitError::Summary(ConsolidationFailure::Embedding))?;
        ConsolidatedSummary::new(text, Box::new(vector), embedder.fingerprint())
            .map_err(|_| ConsolidationCommitError::Summary(ConsolidationFailure::InvalidSummary))
    }
}

impl SpaceConsolidationPort for SpaceConsolidationAdapter {
    fn observe_consolidation(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        sample: brain_core::derivation_timing::Sample,
    ) {
        self.owner.observe_consolidation(target, memory, sample);
    }

    /// The spaces whose `Consolidation` hint is set, resident spaces first.
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).consolidation_targets(limit))
    }

    /// The target's queued memories and their similarity neighbourhood, from
    /// one snapshot of its published generation.
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, ConsolidationGraph> {
        Box::pin(Arc::clone(&self.owner).consolidation_graph(target, limit))
    }

    /// Commits one step of a plan as one record on the target's write lane;
    /// a consolidation is summarised and embedded first.
    fn commit(&self, target: SpaceDerivationTarget, commit: PlannedCommit) -> CommitFuture<'_> {
        Box::pin(async move {
            match commit {
                PlannedCommit::Settle { memories } => Ok(Arc::clone(&self.owner)
                    .commit_consolidation(target, ConsolidationCommit::Settle { memories })
                    .await?),
                PlannedCommit::Consolidate {
                    cluster,
                    also_settles,
                } => self.consolidate(target, cluster, also_settles).await,
            }
        })
    }

    /// Clears the target's `Consolidation` hint when its queue is still
    /// empty.
    fn clear_pending(&self, target: SpaceDerivationTarget) -> PortFuture<'_, bool> {
        Box::pin(Arc::clone(&self.owner).clear_consolidation_hint(target))
    }
}

#[cfg(test)]
mod tests {
    use brain_llm::client::LlmFuture;
    use brain_llm::{CredentialFuture, LlmClient, LlmError, LlmResponse};
    use std::sync::Mutex;

    use super::*;

    fn request(number: u128) -> RequestId {
        RequestId::from(number.to_be_bytes())
    }

    fn summary(text: &str) -> ConsolidatedSummary {
        ConsolidatedSummary::new(
            text.into(),
            Box::new([0.5; brain_embed::VECTOR_DIM]),
            [1; 16],
        )
        .unwrap()
    }

    #[test]
    fn made_summary_is_reused_only_for_its_request() {
        let mut made = MadeSummaries::default();
        made.keep(request(1), summary("retained"));
        assert!(made.get(request(1)).is_some());
        assert!(made.get(request(2)).is_none());
    }

    #[test]
    fn ninth_made_summary_evicts_the_oldest() {
        let mut made = MadeSummaries::default();
        for number in 1..=9 {
            made.keep(request(number), summary("retained"));
        }
        assert!(made.get(request(1)).is_none());
        for number in 2..=9 {
            assert!(made.get(request(number)).is_some());
        }
    }

    #[test]
    fn forgetting_a_made_summary_removes_it() {
        let mut made = MadeSummaries::default();
        made.keep(request(1), summary("retained"));
        made.forget(request(1));
        assert!(made.get(request(1)).is_none());
    }

    #[test]
    fn keeping_a_summary_twice_replaces_its_entry() {
        let mut made = MadeSummaries::default();
        made.keep(request(1), summary("first"));
        made.keep(request(1), summary("replacement"));
        assert_eq!(made.entries.len(), 1);
        assert!(made.get(request(1)).is_some());
    }

    /// What the stub provider answers.
    #[derive(Clone)]
    enum Reply {
        Text { content: String, truncated: bool },
        Fails(fn() -> LlmError),
    }

    fn text(content: &str) -> Reply {
        Reply::Text {
            content: content.into(),
            truncated: false,
        }
    }

    fn billed(content: &str, truncated: bool) -> LlmResponse {
        LlmResponse {
            content: content.into(),
            tokens_in: 0,
            tokens_out: 0,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
            cost_micro_usd: 0,
            model_version: "stub".into(),
            truncated,
        }
    }

    /// Answers every request with `reply` and keeps the requests it saw.
    struct StubClient {
        reply: Reply,
        requests: Mutex<Vec<LlmRequest>>,
    }

    impl LlmClient for StubClient {
        fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a> {
            self.requests.lock().unwrap().push(request);
            let reply = match &self.reply {
                Reply::Text { content, truncated } => Ok(billed(content, *truncated)),
                Reply::Fails(error) => Err(error()),
            };
            Box::pin(async move { reply })
        }

        fn model(&self) -> &str {
            "stub"
        }

        fn model_id_hash(&self) -> u64 {
            0
        }
    }

    /// A namespace that registered no key.
    struct Keyless;

    impl LlmCredentialResolver for Keyless {
        fn client_for<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CredentialFuture<'a> {
            Box::pin(async { CredentialOutcome::Missing })
        }

        fn can_serve(&self, _: &str, _: Option<&str>) -> Option<bool> {
            Some(false)
        }

        fn missing_reason(&self, namespace: &str) -> String {
            format!("namespace `{namespace}` has no LLM provider credential")
        }
    }

    fn stub(reply: Reply) -> Arc<StubClient> {
        Arc::new(StubClient {
            reply,
            requests: Mutex::new(Vec::new()),
        })
    }

    fn summarize(
        resolver: Arc<dyn LlmCredentialResolver>,
    ) -> Result<String, ConsolidationCommitError> {
        let texts = ["first memory".to_owned(), "second memory".to_owned()];
        futures_lite::future::block_on(ClusterSummarizer::new(resolver).summarize("acme", &texts))
    }

    fn summary_with(reply: Reply) -> Result<String, ConsolidationCommitError> {
        summarize(Arc::new(brain_llm::FixedResolver::new(stub(reply))))
    }

    #[test]
    fn summary_comes_from_the_namespace_credential_over_every_source() {
        let client = stub(text("  one summary \n"));
        let resolver = Arc::new(brain_llm::FixedResolver::new(client.clone()));
        assert_eq!(summarize(resolver).unwrap(), "one summary");
        let requests = client.requests.lock().unwrap();
        let [request] = requests.as_slice() else {
            panic!("one request: {requests:?}");
        };
        let [message] = request.messages.as_slice() else {
            panic!("one message: {:?}", request.messages);
        };
        assert!(message.content.contains("1. first memory"));
        assert!(message.content.contains("2. second memory"));
    }

    /// A reasoning model refuses any explicit temperature, so the request
    /// asks for nothing a model may refuse and leaves room for reasoning.
    #[test]
    fn the_summary_request_asks_for_nothing_a_model_may_refuse() {
        let client = stub(text("one summary"));
        let resolver = Arc::new(brain_llm::FixedResolver::new(client.clone()));
        summarize(resolver).unwrap();
        let requests = client.requests.lock().unwrap();
        let request = &requests[0];
        assert_eq!(request.temperature, 0.0, "the provider's default");
        assert!(request.response_schema.is_none());
        assert_eq!(request.max_tokens, SUMMARY_MAX_TOKENS);
    }

    #[test]
    fn no_credential_answers_no_credential_and_writes_nothing() {
        let error = summarize(Arc::new(Keyless)).unwrap_err();
        assert!(
            matches!(
                &error,
                ConsolidationCommitError::Owner(SpaceDerivationPortError::NoCredential(reason))
                    if reason.contains("acme")
            ),
            "{error:?}"
        );
    }

    /// Each way a provider reply fails is refused with its own reason, and
    /// no provider text rides on the error.
    #[test]
    fn each_failed_summary_answers_its_typed_reason() {
        let cases: [(Reply, ConsolidationFailure); 11] = [
            (text("  \n"), ConsolidationFailure::EmptyReply),
            (
                Reply::Text {
                    content: "Joanna finished her screenplay and".into(),
                    truncated: true,
                },
                ConsolidationFailure::Truncated,
            ),
            (
                Reply::Fails(|| LlmError::BudgetExhausted {
                    output_tokens: 4096,
                    thinking_tokens: 4096,
                    billed: Box::new(billed("", true)),
                }),
                ConsolidationFailure::Truncated,
            ),
            (
                Reply::Fails(|| LlmError::EmptyContent {
                    reason: "content filter".into(),
                    billed: billed("", false),
                }),
                ConsolidationFailure::EmptyReply,
            ),
            (
                Reply::Fails(|| LlmError::ProviderError {
                    status: 400,
                    message: "secret provider body".into(),
                }),
                ConsolidationFailure::ProviderRejected,
            ),
            (
                Reply::Fails(|| LlmError::ProviderError {
                    status: 502,
                    message: "bad gateway".into(),
                }),
                ConsolidationFailure::ProviderUnavailable,
            ),
            (
                Reply::Fails(|| LlmError::ProviderError {
                    status: 501,
                    message: "not implemented".into(),
                }),
                ConsolidationFailure::ProviderRejected,
            ),
            (
                Reply::Fails(|| LlmError::OutputDecodeFailed {
                    reason: "missing choices".into(),
                }),
                ConsolidationFailure::MalformedReply,
            ),
            (
                Reply::Fails(|| LlmError::RateLimit {
                    retry_after_ms: 1_000,
                }),
                ConsolidationFailure::ProviderThrottled,
            ),
            (
                Reply::Fails(|| LlmError::Auth { provider: "openai" }),
                ConsolidationFailure::CredentialRejected,
            ),
            (
                Reply::Fails(|| LlmError::Timeout),
                ConsolidationFailure::ProviderUnavailable,
            ),
        ];
        for (reply, expected) in cases {
            match summary_with(reply) {
                Err(ConsolidationCommitError::Summary(failure)) => {
                    assert_eq!(failure, expected);
                }
                other => panic!("expected {expected}: {other:?}"),
            }
        }
    }

    /// Replies that cannot be a summary count toward giving the cluster up;
    /// an unreachable or throttling provider only defers the space.
    #[test]
    fn only_a_reply_that_repeats_its_failure_is_persistent() {
        for persistent in [
            ConsolidationFailure::Truncated,
            ConsolidationFailure::EmptyReply,
            ConsolidationFailure::MalformedReply,
            ConsolidationFailure::ProviderRejected,
            ConsolidationFailure::InvalidSummary,
        ] {
            assert!(persistent.is_persistent(), "{persistent}");
        }
        for transient in [
            ConsolidationFailure::ProviderThrottled,
            ConsolidationFailure::ProviderUnavailable,
            ConsolidationFailure::CredentialRejected,
            ConsolidationFailure::Embedding,
            ConsolidationFailure::Owner,
        ] {
            assert!(!transient.is_persistent(), "{transient}");
        }
    }
}
