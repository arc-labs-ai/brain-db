use serde::Deserialize;

use crate::error::LlmError;

use super::{
    OpenAIChoice, OpenAIChoiceMessage, OpenAIResponseBody, OpenAIUsage, READ_IDLE, RESPONSE_LIMIT,
};

#[derive(Deserialize)]
struct Chunk {
    #[serde(default)]
    model: String,
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<OpenAIUsage>,
    error: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Default, Deserialize)]
struct Delta {
    content: Option<String>,
    refusal: Option<String>,
}

#[derive(Default)]
struct Assembly {
    model: String,
    text: String,
    usage: Option<OpenAIUsage>,
    finish: Option<String>,
    refused: bool,
}

impl Assembly {
    fn event(&mut self, data: &[u8]) -> Result<Option<OpenAIResponseBody>, LlmError> {
        if data == b"[DONE]" {
            if self.finish.is_none() {
                return Err(LlmError::StreamInterrupted);
            }
            let usage = self
                .usage
                .take()
                .ok_or_else(|| invalid("OpenAI SSE response omitted usage"))?;
            return Ok(Some(OpenAIResponseBody {
                model: std::mem::take(&mut self.model),
                choices: vec![OpenAIChoice {
                    message: OpenAIChoiceMessage {
                        content: Some(std::mem::take(&mut self.text)),
                    },
                    finish_reason: if self.refused {
                        Some("content_filter".into())
                    } else {
                        self.finish.take()
                    },
                }],
                usage,
            }));
        }
        let update: Chunk =
            serde_json::from_slice(data).map_err(|_| invalid("invalid OpenAI SSE event"))?;
        if update.error.is_some() {
            return Err(LlmError::ProviderError {
                status: 502,
                message: "OpenAI returned an SSE error".into(),
            });
        }
        if self.model.is_empty() {
            self.model = update.model;
        }
        if let Some(usage) = update.usage {
            self.usage = Some(usage);
        }
        if !update.choices.is_empty() {
            let [choice] = update.choices.as_slice() else {
                return Err(invalid("OpenAI SSE returned multiple choices"));
            };
            if choice.index != 0 || self.finish.is_some() {
                return Err(invalid(
                    "OpenAI SSE choice arrived outside its expected sequence",
                ));
            }
            if let Some(content) = &choice.delta.content {
                self.text.push_str(content);
            }
            self.refused |= choice
                .delta
                .refusal
                .as_ref()
                .is_some_and(|refusal| !refusal.is_empty());
            self.finish.clone_from(&choice.finish_reason);
        }
        Ok(None)
    }
}

pub async fn read(
    response: reqwest::Response,
    received: impl FnMut(usize),
) -> Result<OpenAIResponseBody, LlmError> {
    let mut assembly = Assembly::default();
    crate::providers::sse::read(response, READ_IDLE, RESPONSE_LIMIT, received, |event| {
        assembly.event(event)
    })
    .await
}

fn invalid(reason: &str) -> LlmError {
    LlmError::OutputDecodeFailed {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::{negotiation::Features, openai::decode_openai_response};
    use crate::{LlmMessage, LlmRequest, LlmRole};

    fn piece(assembly: &mut Assembly, value: serde_json::Value) {
        assert!(assembly
            .event(value.to_string().as_bytes())
            .unwrap()
            .is_none());
    }

    #[test]
    fn streamed_text_and_usage_are_assembled_in_order() {
        let mut assembly = Assembly::default();
        piece(
            &mut assembly,
            serde_json::json!({"model":"fixture","choices":[{"delta":{"content":"{\"assertions\":"}}]}),
        );
        piece(
            &mut assembly,
            serde_json::json!({"choices":[{"delta":{"content":"[]}"},"finish_reason":"stop"}]}),
        );
        piece(
            &mut assembly,
            serde_json::json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20}}),
        );
        let reply = assembly.event(b"[DONE]").unwrap().unwrap();
        assert_eq!(
            reply.choices[0].message.content.as_deref(),
            Some(r#"{"assertions":[]}"#)
        );
        assert_eq!(reply.usage.completion_tokens, 20);
    }

    #[test]
    fn streamed_empty_length_stop_preserves_the_billed_budget_exhaustion() {
        let mut assembly = Assembly::default();
        piece(
            &mut assembly,
            serde_json::json!({"model":"gpt-6-luna","choices":[{"finish_reason":"length"}]}),
        );
        piece(
            &mut assembly,
            serde_json::json!({"usage":{"prompt_tokens":10,"completion_tokens":20,"completion_tokens_details":{"reasoning_tokens":20}}}),
        );
        let reply = assembly.event(b"[DONE]").unwrap().unwrap();
        let request = LlmRequest::new("gpt-6-luna", "task");
        assert!(matches!(
            decode_openai_response(reply, &request, Features::none()),
            Err(LlmError::BudgetExhausted {
                output_tokens: 20,
                thinking_tokens: 20,
                ..
            })
        ));
    }

    #[test]
    fn streamed_refusal_is_typed_and_an_incomplete_stream_is_rejected() {
        let mut assembly = Assembly::default();
        assert!(matches!(
            assembly.event(b"[DONE]"),
            Err(LlmError::StreamInterrupted)
        ));
        piece(
            &mut assembly,
            serde_json::json!({"model":"gpt-6-luna","choices":[{"delta":{"refusal":"refused"},"finish_reason":"stop"}]}),
        );
        piece(
            &mut assembly,
            serde_json::json!({"usage":{"prompt_tokens":10,"completion_tokens":20}}),
        );
        let reply = assembly.event(b"[DONE]").unwrap().unwrap();
        let mut request = LlmRequest::new("gpt-6-luna", "task");
        request.messages.insert(
            0,
            LlmMessage {
                role: LlmRole::CachedUserContext,
                content: "memory".into(),
            },
        );
        assert!(matches!(
            decode_openai_response(reply, &request, Features::none()),
            Err(LlmError::Refused { .. })
        ));
    }

    fn compose_request(system: &str, memory: &str, task: &str) -> LlmRequest {
        let mut request = LlmRequest::new("gpt-6-luna", task);
        request
            .system_blocks
            .push(crate::types::SystemBlock::cached(system));
        request.response_schema = Some(serde_json::json!({"type": "object"}));
        request.messages.insert(
            0,
            LlmMessage {
                role: LlmRole::CachedUserContext,
                content: memory.into(),
            },
        );
        request
    }

    #[test]
    fn compose_calls_for_different_memories_share_one_prompt_cache_key() {
        let first = super::super::OpenAIRequestBody::from(&compose_request(
            "instructions",
            "first memory",
            "extract",
        ));
        let second = super::super::OpenAIRequestBody::from(&compose_request(
            "instructions",
            "another memory",
            "follow-up task",
        ));
        assert!(first.prompt_cache_key.is_some());
        assert_eq!(first.prompt_cache_key, second.prompt_cache_key);
        assert!(first.stream);
        assert!(first.stream_options.unwrap().include_usage);
        assert!(first.max_completion_tokens.is_none());
    }

    #[test]
    fn a_changed_shared_prefix_changes_the_prompt_cache_key() {
        let base = compose_request("instructions", "memory", "extract");
        let mut schema = base.clone();
        schema.response_schema = Some(serde_json::json!({"type": "array"}));
        let keys = [
            base,
            compose_request("other instructions", "memory", "extract"),
            schema,
        ]
        .map(|request| super::super::OpenAIRequestBody::from(&request).prompt_cache_key);
        assert_ne!(keys[0], keys[1]);
        assert_ne!(keys[0], keys[2]);
    }

    #[test]
    fn the_shared_prefix_leads_the_compose_request_body() {
        let body = serde_json::to_value(super::super::OpenAIRequestBody::from(&compose_request(
            "instructions",
            "memory",
            "extract",
        )))
        .unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "instructions");
        assert_eq!(messages[1]["content"], "memory");
        assert_eq!(messages[2]["content"], "extract");
    }
}
