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

/// One SSE event, named by its `type` field. An unknown type is `Other`.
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
        usage: Usage,
    },
    MessageStop,
    Error {
        error: ProviderFault,
    },
    Other,
}

/// The `type` field of an SSE event.
#[derive(Deserialize)]
struct EventType {
    #[serde(rename = "type")]
    kind: EventKind,
}

/// The event types the reassembly reads; any other type is `Other`.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum EventKind {
    MessageStart,
    ContentBlockStart,
    ContentBlockDelta,
    ContentBlockStop,
    MessageDelta,
    MessageStop,
    Error,
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct MessageStartFields {
    message: Message,
}

#[derive(Deserialize)]
struct ContentBlockStartFields {
    index: usize,
    content_block: Content,
}

#[derive(Deserialize)]
struct ContentBlockDeltaFields {
    index: usize,
    delta: ContentDelta,
}

#[derive(Deserialize)]
struct ContentBlockStopFields {
    index: usize,
}

#[derive(Deserialize)]
struct MessageDeltaFields {
    delta: MessageDelta,
    #[serde(default)]
    usage: Usage,
}

#[derive(Deserialize)]
struct ErrorFields {
    error: ProviderFault,
}

impl Event {
    /// Decode one event's JSON: its `type` first, then that type's fields
    /// from the same bytes, so every number is read by the JSON parser
    /// itself.
    fn decode(data: &[u8]) -> Result<Self, serde_json::Error> {
        let EventType { kind } = serde_json::from_slice(data)?;
        Ok(match kind {
            EventKind::MessageStart => {
                let MessageStartFields { message } = serde_json::from_slice(data)?;
                Self::MessageStart { message }
            }
            EventKind::ContentBlockStart => {
                let ContentBlockStartFields {
                    index,
                    content_block,
                } = serde_json::from_slice(data)?;
                Self::ContentBlockStart {
                    index,
                    content_block,
                }
            }
            EventKind::ContentBlockDelta => {
                let ContentBlockDeltaFields { index, delta } = serde_json::from_slice(data)?;
                Self::ContentBlockDelta { index, delta }
            }
            EventKind::ContentBlockStop => {
                let ContentBlockStopFields { index } = serde_json::from_slice(data)?;
                Self::ContentBlockStop { index }
            }
            EventKind::MessageDelta => {
                let MessageDeltaFields { delta, usage } = serde_json::from_slice(data)?;
                Self::MessageDelta { delta, usage }
            }
            EventKind::MessageStop => Self::MessageStop,
            EventKind::Error => {
                let ErrorFields { error } = serde_json::from_slice(data)?;
                Self::Error { error }
            }
            EventKind::Other => Self::Other,
        })
    }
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

pub async fn read(
    response: reqwest::Response,
    idle: ReadIdle,
    received: impl FnMut(usize),
) -> Result<Outcome, LlmError> {
    let mut assembly = Assembly::default();
    crate::providers::sse::read(response, idle, RESPONSE_LIMIT, received, |data| {
        let event = Event::decode(data).map_err(|_| decode_error("invalid Anthropic SSE event"))?;
        assembly.event(event)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(assembly: &mut Assembly, event: &str) -> Option<Outcome> {
        let event = Event::decode(event.as_bytes()).expect("a valid event");
        assembly.event(event).expect("an expected event")
    }

    /// Every numeric field of a streamed message — block indices and token
    /// counts — is read from the provider's bytes, whatever number
    /// representation the JSON parser is built with.
    #[test]
    fn a_streamed_message_keeps_its_block_indices_and_token_counts() {
        let mut assembly = Assembly::default();
        let events = [
            r#"{"type":"message_start","message":{"model":"m","content":[],"usage":{"input_tokens":12,"output_tokens":1},"stop_reason":null,"stop_details":null}}"#,
            r#"{"type":"ping"}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hel"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_details":null},"usage":{"output_tokens":7}}"#,
        ];
        for event in events {
            assert!(feed(&mut assembly, event).is_none());
        }
        let Some(Outcome::Message(message)) = feed(&mut assembly, r#"{"type":"message_stop"}"#)
        else {
            panic!("message_stop completes the message");
        };
        assert_eq!(message.content.len(), 1);
        assert_eq!(message.content[0].text, "hello");
        assert_eq!(message.usage.input_tokens, Some(12));
        assert_eq!(message.usage.output_tokens, Some(7));
    }

    /// An error event decodes to the provider's fault, read from the same
    /// bytes whatever number representation the JSON parser is built with.
    #[test]
    fn an_error_event_decodes_to_the_providers_fault() {
        let mut assembly = Assembly::default();
        let Some(Outcome::Error(fault)) = feed(
            &mut assembly,
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded","retry":1.5}}"#,
        ) else {
            panic!("an error event ends the stream with the provider's fault");
        };
        assert_eq!(fault.kind, "overloaded_error");
        assert_eq!(fault.message, "Overloaded");
    }

    /// An event without a `type` is not an event.
    #[test]
    fn an_event_without_a_type_is_refused() {
        assert!(Event::decode(br#"{"index":0}"#).is_err());
    }
}
