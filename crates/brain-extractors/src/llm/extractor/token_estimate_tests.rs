use std::sync::Arc;
use std::time::Duration;

use brain_core::{ExtractorId, MemoryId};
use brain_llm::client::LlmFuture;
use brain_llm::{LlmClient, LlmError, LlmRequest};
use brain_protocol::schema::ExtractorTarget;

use super::{render_prompt_with_context, LlmExtractor, LlmExtractorInner};
use crate::framework::assertion_stages::estimate_tokens;

/// A client that is never asked to complete; building a request makes no call.
struct UncalledClient;

impl LlmClient for UncalledClient {
    fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
        Box::pin(async {
            Err(LlmError::ProviderError {
                status: 500,
                message: "building a request makes no provider call".into(),
            })
        })
    }

    fn model(&self) -> &str {
        "uncalled"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash("uncalled")
    }
}

fn extractor() -> LlmExtractor {
    LlmExtractor::new(
        ExtractorId::from(7),
        "acme:token_estimate".into(),
        ExtractorTarget::Entity {
            entity_type: "fixture:Person".into(),
        },
        0.0,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver: Arc::new(brain_llm::FixedResolver::new(Arc::new(UncalledClient))),
            model: "uncalled".into(),
            cache: None,
            prompt: "{TEXT}".into(),
            examples: None,
            response_schema: None,
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    )
}

/// One token per non-ASCII character: a CJK memory of N characters reports at
/// least N input tokens, on the path with no extractor context.
#[test]
fn a_prompt_without_context_reports_one_token_per_cjk_character() {
    let memory_text = "記".repeat(1_000);

    let (body, stats) = render_prompt_with_context(
        "{TEXT}",
        &memory_text,
        &[],
        None,
        0,
        MemoryId::pack(0, 1, 0),
    );

    assert_eq!(stats.approx_input_tokens, estimate_tokens(&body) as u64);
    assert!(stats.approx_input_tokens >= 1_000);
}

/// The request's reported input tokens are the estimate of the final user
/// message, speaker line included, counting one token per CJK character.
#[test]
fn a_built_request_reports_its_final_user_message_estimate() {
    let ext = extractor();
    let inner = ext.inner.as_ref().unwrap().clone();
    let memory_text = "記".repeat(1_000);

    let (request, stats) = ext.build_request(
        &inner,
        "uncalled",
        MemoryId::pack(0, 1, 0),
        &memory_text,
        Some("話者"),
        &[],
        None,
        None,
        None,
        None,
        None,
        0,
    );

    let body = &request.messages[0].content;
    assert_eq!(stats.approx_input_tokens, estimate_tokens(body) as u64);
    assert!(stats.approx_input_tokens >= 1_002);
}
