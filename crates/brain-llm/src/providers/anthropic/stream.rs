//! Reassemble one bounded Messages SSE response.

use serde::Deserialize;

use super::{
    decode_error, BlockKind, Content, Message, ProviderFault, StopDetails, StopReason, Usage,
    RESPONSE_LIMIT,
};
use crate::error::LlmError;
use crate::provider_http::ReadIdle;

pub enum Outcome {
    Message(Message),
    Error(ProviderFault),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event {
    MessageStart {
        message: Message,
    },
    ContentBlockStart {
        index: usize,
        content_block: Content,
    },
    ContentBlockDelta {
        index: usize,
        delta: ContentDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: MessageDelta,
        #[serde(default)]
        usage: Usage,
    },
    MessageStop,
    Error {
        error: ProviderFault,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentDelta {
    TextDelta {
        text: String,
    },
    InputJsonDelta {
        partial_json: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct MessageDelta {
    stop_reason: Option<StopReason>,
    stop_details: Option<StopDetails>,
}

#[derive(Default)]
struct Assembly {
    message: Option<Message>,
    open: Option<OpenBlock>,
}

struct OpenBlock {
    index: usize,
    arguments: Option<String>,
}

impl Assembly {
    fn event(&mut self, event: Event) -> Result<Option<Outcome>, LlmError> {
        match event {
            Event::Error { error } => return Ok(Some(Outcome::Error(error))),
            Event::Other => return Ok(None),
            Event::MessageStart { message } => {
                if self.message.is_some() {
                    return Err(decode_error("repeated message_start"));
                }
                self.message = Some(message);
                return Ok(None);
            }
            _ => {}
        }
        let message = self
            .message
            .as_mut()
            .ok_or_else(|| decode_error("SSE event preceded message_start"))?;
        match event {
            Event::ContentBlockStart {
                index,
                content_block,
            } => {
                if self.open.is_some() || index != message.content.len() {
                    return Err(decode_error("unexpected SSE content block index"));
                }
                message.content.push(content_block);
                self.open = Some(OpenBlock {
                    index,
                    arguments: None,
                });
            }
            Event::ContentBlockDelta { index, delta } => {
                let open = self
                    .open
                    .as_mut()
                    .filter(|open| open.index == index)
                    .ok_or_else(|| decode_error("SSE delta has no open content block"))?;
                let content = &mut message.content[index];
                match delta {
                    ContentDelta::TextDelta { text } if content.kind == BlockKind::Text => {
                        content.text.push_str(&text);
                    }
                    ContentDelta::InputJsonDelta { partial_json }
                        if content.kind == BlockKind::ToolUse =>
                    {
                        open.arguments
                            .get_or_insert_with(String::new)
                            .push_str(&partial_json);
                    }
                    ContentDelta::Other => {}
                    _ => {
                        return Err(decode_error(
                            "SSE delta type differs from its content block",
                        ))
                    }
                }
            }
            Event::ContentBlockStop { index } => {
                let open = self
                    .open
                    .take()
                    .filter(|open| open.index == index)
                    .ok_or_else(|| decode_error("SSE block stop has no open content block"))?;
                if let Some(arguments) = open.arguments {
                    // The stop reason takes precedence over partial tool arguments.
                    message.content[index].input = serde_json::from_str(&arguments).ok();
                }
            }
            Event::MessageDelta { delta, usage } => {
                message.stop_reason = delta.stop_reason.or(message.stop_reason);
                message.stop_details = delta.stop_details.or(message.stop_details.take());
                message.usage.update(usage);
            }
            Event::MessageStop => {
                if self.open.is_some() || message.stop_reason.is_none() {
                    return Err(decode_error("incomplete Anthropic SSE message"));
                }
                return Ok(self.message.take().map(Outcome::Message));
            }
            Event::MessageStart { .. } | Event::Error { .. } | Event::Other => unreachable!(),
        }
        Ok(None)
    }
}

pub async fn read(response: reqwest::Response, idle: ReadIdle) -> Result<Outcome, LlmError> {
    let mut assembly = Assembly::default();
    crate::providers::sse::read(
        response,
        idle,
        RESPONSE_LIMIT,
        |_| {},
        |data| {
            let event = serde_json::from_slice(data)
                .map_err(|_| decode_error("invalid Anthropic SSE event"))?;
            assembly.event(event)
        },
    )
    .await
}
