use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::*;
use crate::types::{LlmMessage, SystemBlock};

const MODEL: &str = "claude-sonnet-5-5";
const GRAMMAR: &str = "The compiled grammar is too large";
const QUOTA: &str = "You have reached your specified API usage limits";

struct Reply {
    status: u16,
    body: String,
    retry_after: Option<&'static str>,
    sse: bool,
    stall: Option<Duration>,
}

impl Reply {
    fn json(status: u16, json: Value) -> Self {
        Self {
            status,
            body: json.to_string(),
            retry_after: None,
            sse: false,
            stall: None,
        }
    }

    fn error(status: u16, message: &str) -> Self {
        Self::json(
            status,
            json!({"type":"error","error":{"type":"invalid_request_error","message":message}}),
        )
    }

    fn sse(body: String) -> Self {
        Self {
            status: 200,
            body,
            retry_after: None,
            sse: true,
            stall: None,
        }
    }
}

struct Seen {
    request_line: String,
    headers: String,
    body: Value,
}

type Requests = Arc<Mutex<Vec<Seen>>>;

async fn server(replies: Vec<Reply>) -> (String, Requests) {
    crate::egress::enable_test_development();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let replies = Arc::new(Mutex::new(VecDeque::from(replies)));
    let requests = Requests::default();
    let seen = Arc::clone(&requests);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let seen = Arc::clone(&seen);
            let replies = Arc::clone(&replies);
            tokio::spawn(async move {
                let mut headers = Vec::new();
                while !headers.ends_with(b"\r\n\r\n") && headers.len() < 32_768 {
                    let Ok(byte) = socket.read_u8().await else {
                        return;
                    };
                    headers.push(byte);
                }
                let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
                let length = headers
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("content-length: ")
                            .map(|n| n.parse::<usize>().unwrap())
                    })
                    .unwrap_or_default();
                let mut body = vec![0; length];
                socket.read_exact(&mut body).await.unwrap();
                seen.lock().unwrap().push(Seen {
                    request_line: headers.lines().next().unwrap().into(),
                    headers,
                    body: serde_json::from_slice(&body).unwrap_or(Value::Null),
                });
                let reply = replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| Reply::error(418, "unexpected attempt"));
                let mime = if reply.sse {
                    "text/event-stream"
                } else {
                    "application/json"
                };
                let retry_after = reply
                    .retry_after
                    .map(|delay| format!("retry-after: {delay}\r\n"))
                    .unwrap_or_default();
                let head = format!(
                    "HTTP/1.1 {} Provider\r\ncontent-type: {mime}\r\ncontent-length: {}\r\nconnection: close\r\n{retry_after}\r\n",
                    reply.status, reply.body.len(),
                );
                if socket.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                if let Some(stall) = reply.stall {
                    let _ = socket.write_all(&reply.body.as_bytes()[..1]).await;
                    tokio::time::sleep(stall).await;
                    let _ = socket.write_all(&reply.body.as_bytes()[1..]).await;
                } else if reply.sse {
                    for fragment in reply.body.as_bytes().chunks(19) {
                        if socket.write_all(fragment).await.is_err() {
                            return;
                        }
                    }
                } else {
                    let _ = socket.write_all(reply.body.as_bytes()).await;
                }
            });
        }
    });
    (format!("http://{addr}/v1"), requests)
}

fn client(url: &str, api_key: &str) -> AnthropicClient {
    AnthropicClient::with_endpoint(Arc::new(TenantGate::new(4, 1 << 20)), MODEL, api_key, url)
}

fn schema() -> Value {
    json!({
        "title": "findings",
        "type": "object",
        "properties": {"entities": {"type":"array","minItems":1,"items":{"type":"string"}}},
        "required": ["entities"], "additionalProperties": false,
    })
}

fn structured() -> LlmRequest {
    let mut request = LlmRequest::new(MODEL, "extract this");
    request.max_tokens = 16_000;
    request.response_schema = Some(schema());
    request
}

fn text(text: &str, reason: &str) -> Value {
    json!({
        "model": MODEL, "stop_reason": reason,
        "content": [{"type":"text","text":text}],
        "usage":{"input_tokens":17, "output_tokens":21,"cache_read_input_tokens":9,
            "cache_creation_input_tokens":7,"output_tokens_details":{"thinking_tokens":8}}
    })
}

#[tokio::test]
async fn sends_structured_output_and_effort_with_cached_memory_before_the_task() {
    let reply = sse(&[
        json!({"type":"message_start","message":{"model":MODEL,"content":[],
            "usage":{"input_tokens":17,"cache_creation_input_tokens":7,"cache_read_input_tokens":9}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":r#"{"entities":["otter"]}"#}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},
            "usage":{"output_tokens":21,"output_tokens_details":{"thinking_tokens":8}}}),
        json!({"type":"message_stop"}),
    ]);
    let (url, requests) = server(vec![Reply::sse(reply)]).await;
    let mut request = structured();
    request.system_blocks = vec![SystemBlock::cached("stable system/schema")];
    request.messages.insert(
        0,
        LlmMessage {
            role: LlmRole::CachedUserContext,
            content: "same memory".into(),
        },
    );
    let diagnostics = ProviderCallDiagnostics::new("");
    let result = client(&url, "fake-key")
        .complete_observed(request, diagnostics.clone())
        .await
        .unwrap();
    assert_eq!(result.content, r#"{"entities":["otter"]}"#);
    assert_eq!(
        (
            result.cache_read_input_tokens,
            result.cache_creation_input_tokens
        ),
        (9, 7)
    );
    let seen = requests.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].request_line, "post /v1/messages http/1.1");
    assert!(seen[0]
        .headers
        .contains("anthropic-version: 2023-06-01\r\n"));
    let body = &seen[0].body;
    assert_eq!(body["output_config"]["effort"], "high");
    assert_eq!(body["output_config"]["format"]["type"], "json_schema");
    assert_eq!(body["output_config"]["format"]["schema"], schema());
    assert_eq!(body["stream"], true);
    assert_eq!(body["thinking"]["type"], "adaptive");
    for absent in ["tools", "tool_choice"] {
        assert!(body.get(absent).is_none());
    }
    assert_eq!(body["system"][0]["text"], "stable system/schema");
    assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
    let content = &body["messages"][0]["content"];
    assert_eq!(content[0]["text"], "same memory");
    assert_eq!(content[0]["cache_control"]["type"], "ephemeral");
    assert_eq!(content[1]["text"], "extract this");
    assert!(content[1].get("cache_control").is_none());
    let detail = serde_json::to_value(diagnostics.snapshot()).unwrap();
    assert_eq!(detail["thinking_tokens"], 8);
    assert_eq!(detail["stop_reason"], "end_turn");
}

#[test]
fn serializes_at_most_four_breakpoints_without_dropping_prompt_blocks() {
    let mut request = structured();
    request.system_blocks = (0..6).map(|i| SystemBlock::cached(i.to_string())).collect();
    request.messages.insert(
        0,
        LlmMessage {
            role: LlmRole::CachedUserContext,
            content: "memory".into(),
        },
    );
    let body = serde_json::to_value(RequestBody::new(&request, None, 16_000)).unwrap();
    let system = body["system"].as_array().unwrap();
    assert_eq!(system.len(), 6);
    assert_eq!(
        system
            .iter()
            .filter(|block| block.get("cache_control").is_some())
            .count(),
        3
    );
    assert_eq!(body["messages"][0]["content"][0]["text"], "memory");
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );
}

#[test]
fn sanitizer_closes_objects_and_makes_optional_properties_nullable() {
    let original = json!({
        "type":"object", "additionalProperties":true,
        "properties":{
            "count":{"type":"integer","minimum":1,"maximum":9,"multipleOf":2},
            "rows":{"type":"array","items":{"$ref":"#/$defs/row"},"minItems":1,"maxItems":9,"uniqueItems":true},
            "date":{"type":"string","format":"date","minLength":2,"maxLength":10},
            "choice":{"type":["object","null"],"properties":{"flag":{"const":true}}},
            "both":{"allOf":[{"type":"string"},{"enum":["yes"]}]}
        },
        "required":["count","rows","choice","both"],
        "$defs":{"row":{"type":"object","properties":{"name":{"type":"string"}}}}
    });
    let result = schema::sanitize(&original).unwrap();
    assert_eq!(result["additionalProperties"], false);
    assert_eq!(
        result["required"],
        json!(["both", "choice", "count", "date", "rows"])
    );
    assert_eq!(
        result["properties"]["date"],
        json!({"anyOf":[{"type":"string","format":"date"},{"type":"null"}]})
    );
    assert_eq!(result["properties"]["count"], json!({"type":"integer"}));
    assert_eq!(
        result["properties"]["rows"],
        json!({"type":"array","items":{"$ref":"#/$defs/row"},"minItems":1})
    );
    assert_eq!(
        result["properties"]["choice"]["anyOf"][0]["required"],
        json!(["flag"])
    );
    assert_eq!(result["$defs"]["row"]["additionalProperties"], false);
    assert_eq!(result["properties"]["both"], original["properties"]["both"]);
    assert_eq!(original["additionalProperties"], true);
}

#[test]
fn sanitizer_rejects_recursive_remote_and_unresolved_references() {
    for schema in [
        json!({"type":"object","properties":{"self":{"$ref":"#"}}}),
        json!({"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}}}),
        json!({"$ref":"https://example.invalid/remote"}),
        json!({"$ref":"#/$defs/missing"}),
    ] {
        assert!(matches!(
            schema::sanitize(&schema),
            Err(LlmError::InvalidRequest { .. })
        ));
    }
}

#[tokio::test]
async fn grammar_error_falls_back_to_one_non_strict_auto_tool_and_merges_blocks() {
    let content = json!([
        {"type":"tool_use","name":"emit_result","input":{"entities":["one"]}},
        {"type":"text","text":"some surrounding prose"},
        {"type":"tool_use","name":"emit_result","input":{"entities":["two"]}}
    ]);
    let mut reply = text("", "tool_use");
    reply["content"] = content;
    let (url, requests) = server(vec![Reply::error(400, GRAMMAR), Reply::json(200, reply)]).await;
    let diagnostics = ProviderCallDiagnostics::new("");
    let out = client(&url, "fake-key")
        .complete_observed(structured(), diagnostics.clone())
        .await
        .unwrap();
    assert_eq!(out.content, r#"{"entities":["one","two"]}"#);
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].body.get("tools").is_none());
    assert_eq!(requests[1].body["tool_choice"], json!({"type":"auto"}));
    assert_eq!(requests[1].body["tools"][0]["input_schema"], schema());
    assert!(requests[1].body["tools"][0].get("strict").is_none());
    assert_eq!(requests[1].body["output_config"], json!({"effort":"high"}));
    let detail = serde_json::to_value(diagnostics.snapshot()).unwrap();
    assert_eq!(detail["attempts"][0]["outcome"], "schema_too_large");
    assert_eq!(detail["attempts"][1]["kind"], "tool_auto");
}

#[tokio::test]
async fn a_second_grammar_error_returns_the_schema_name_without_another_fallback() {
    let (url, requests) =
        server(vec![Reply::error(400, GRAMMAR), Reply::error(400, GRAMMAR)]).await;
    let err = client(&url, "fake-key")
        .complete(structured())
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::SchemaTooLarge { schema } if schema == "findings"));
    assert_eq!(requests.lock().unwrap().len(), 2);
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\r\ndata: {}\r\n\r\n",
                event["type"].as_str().unwrap(),
                event
            )
        })
        .collect()
}

fn start() -> Value {
    json!({"type":"message_start","message":{"model":MODEL,"content":[],"stop_reason":null,
        "usage":{"input_tokens":22,"output_tokens":1,"cache_creation_input_tokens":7,"cache_read_input_tokens":9}}})
}

fn stop(reason: &str) -> Value {
    json!({"type":"message_delta","delta":{"stop_reason":reason},
        "usage":{"output_tokens":29,"output_tokens_details":{"thinking_tokens":17}}})
}

#[tokio::test]
async fn streaming_reassembles_text_and_uses_cumulative_usage() {
    let reply = sse(&[
        start(),
        json!({"type":"ping"}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"{\"entities\":["}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"\"नदी\"]}"}}),
        json!({"type":"content_block_stop","index":0}),
        stop("end_turn"),
        json!({"type":"message_stop"}),
    ]);
    let (url, requests) = server(vec![Reply::sse(reply)]).await;
    let mut request = structured();
    request.max_tokens += 1;
    let diagnostics = ProviderCallDiagnostics::new("");
    let result = client(&url, "fake-key")
        .complete_observed(request, diagnostics.clone())
        .await
        .unwrap();
    assert_eq!(result.content, r#"{"entities":["नदी"]}"#);
    assert_eq!(
        (
            result.tokens_in,
            result.tokens_out,
            result.cache_creation_input_tokens,
            result.cache_read_input_tokens
        ),
        (22, 29, 7, 9)
    );
    assert_eq!(requests.lock().unwrap()[0].body["stream"], true);
    let detail = serde_json::to_value(diagnostics.snapshot()).unwrap();
    assert_eq!(detail["stop_reason"], "end_turn");
    assert_eq!(detail["thinking_tokens"], 17);
}

#[tokio::test]
async fn streaming_tool_fragments_are_decoded_after_the_block_is_complete() {
    let reply = sse(&[
        start(),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"emit_result","input":{}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"entities\":["}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"otter\"]}"}}),
        json!({"type":"content_block_stop","index":0}),
        stop("tool_use"),
        json!({"type":"message_stop"}),
    ]);
    let (url, _) = server(vec![Reply::error(400, GRAMMAR), Reply::sse(reply)]).await;
    let mut request = structured();
    request.max_tokens += 1;
    let result = client(&url, "fake-key").complete(request).await.unwrap();
    assert_eq!(result.content, r#"{"entities":["otter"]}"#);
}

#[tokio::test]
async fn max_tokens_is_budget_exhausted_before_partial_json_validation() {
    let reply = sse(&[start(), stop("max_tokens"), json!({"type":"message_stop"})]);
    let (url, _) = server(vec![
        Reply::sse(reply),
        Reply::json(200, text("{", "max_tokens")),
    ])
    .await;
    let client = client(&url, "fake-key");
    let mut request = structured();
    request.max_tokens += 1;
    let error = client.complete(request).await.unwrap_err();
    assert!(matches!(
        error,
        LlmError::BudgetExhausted {
            output_tokens: 29,
            thinking_tokens: 17,
            ..
        }
    ));
    assert!(error.billed_usage().unwrap().truncated);
    let error = client.complete(structured()).await.unwrap_err();
    assert!(matches!(
        error,
        LlmError::BudgetExhausted {
            output_tokens: 21,
            thinking_tokens: 8,
            ..
        }
    ));
}

#[tokio::test]
async fn refusal_keeps_the_category_and_billed_usage() {
    let mut response = text("refusal prose", "refusal");
    response["stop_details"] = json!({"type":"refusal", "category":"general_harms"});
    let (url, _) = server(vec![Reply::json(200, response)]).await;
    let error = client(&url, "fake-key")
        .complete(structured())
        .await
        .unwrap_err();
    assert_eq!(error.billed_usage().unwrap().tokens_out, 21);
    assert!(
        matches!(error, LlmError::Refused { category: Some(category), .. } if category == "general_harms")
    );
}

#[tokio::test]
async fn paused_turn_does_not_decode_as_a_completed_document() {
    let (url, _) = server(vec![Reply::json(
        200,
        text(r#"{"entities":["otter"]}"#, "pause_turn"),
    )])
    .await;
    let error = client(&url, "fake-key")
        .complete(structured())
        .await
        .unwrap_err();
    assert!(matches!(error, LlmError::PausedTurn { .. }));
    assert_eq!(error.billed_usage().unwrap().tokens_out, 21);
}

#[tokio::test]
async fn quota_and_other_bad_requests_are_never_retried() {
    let (url, requests) = server(vec![
        Reply::error(400, QUOTA),
        Reply::error(400, "tool_choice temperature"),
    ])
    .await;
    let client = client(&url, "fake-key");
    let error = client.complete(structured()).await.unwrap_err();
    assert!(matches!(error, LlmError::QuotaExhausted));
    assert_eq!(error.failure_class(), crate::FailureClass::Permanent);
    let error = client.complete(structured()).await.unwrap_err();
    assert!(matches!(error, LlmError::ProviderError { status: 400, .. }));
    assert_eq!(requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn string_encoded_fields_are_decoded_once_with_a_repair_receipt() {
    let document = json!({"entities": "[\"otter\"]"});
    let twice = json!({"entities": serde_json::to_string("[\"otter\"]").unwrap()});
    let (url, _) = server(vec![
        Reply::json(200, text(&document.to_string(), "end_turn")),
        Reply::json(200, text(&twice.to_string(), "end_turn")),
    ])
    .await;
    let client = client(&url, "fake-key");
    let diagnostics = ProviderCallDiagnostics::new("");
    let out = client
        .complete_observed(structured(), diagnostics.clone())
        .await
        .unwrap();
    assert_eq!(out.content, r#"{"entities":["otter"]}"#);
    let detail = serde_json::to_value(diagnostics.snapshot()).unwrap();
    assert_eq!(
        detail["repairs"],
        json!([{"path":"/entities", "kind":"decoded_json_string"}])
    );
    assert!(matches!(
        client.complete(structured()).await.unwrap_err(),
        LlmError::ValidationFailed { path, .. } if path == "/entities"
    ));
}

#[tokio::test]
async fn fallback_and_structured_replies_validate_the_original_constraints() {
    let invalid = r#"{"entities":[]}"#;
    let (url, _) = server(vec![
        Reply::json(200, text(invalid, "end_turn")),
        Reply::error(400, GRAMMAR),
        Reply::json(200, text(invalid, "end_turn")),
    ])
    .await;
    let client = client(&url, "fake-key");
    for _ in 0..2 {
        match client.complete(structured()).await.unwrap_err() {
            LlmError::ValidationFailed { path, billed, .. } => {
                assert_eq!(path, "/entities");
                assert_eq!(billed.tokens_out, 21);
            }
            error => panic!("expected a schema violation, got {error}"),
        }
    }
}

#[test]
fn backoff_doubles_from_the_provider_pace_and_respects_retry_after() {
    let jitter = RandomState::new();
    let pace = Duration::from_millis(400);
    for retry in 0..8u32 {
        let ceiling = pace * (1 << retry);
        let delay = retry_delay(retry, 0, pace, &jitter);
        assert!(
            delay >= ceiling / 2 && delay <= ceiling,
            "{delay:?} outside [{:?}, {ceiling:?}]",
            ceiling / 2
        );
        assert_eq!(
            retry_delay(retry, 900_000, pace, &jitter),
            Duration::from_secs(900)
        );
    }
    for status in [408, 409, 429, 500, 502, 503, 504, 529] {
        assert!(AttemptError::http(status, 0).retry_after_ms.is_some());
    }
    for status in [400, 401, 402, 403, 404, 422, 425, 501, 520] {
        assert!(AttemptError::http(status, 1).retry_after_ms.is_none());
    }
}

#[tokio::test]
async fn transient_response_waits_for_retry_after_and_receipts_each_attempt() {
    let mut limited = Reply::error(429, "busy");
    limited.retry_after = Some("1.4");
    let (url, requests) = server(vec![
        limited,
        Reply::json(200, text(r#"{"entities":["otter"]}"#, "end_turn")),
    ])
    .await;
    let diagnostics = ProviderCallDiagnostics::new("");
    let started = std::time::Instant::now();
    client(&url, "fake-key")
        .complete_observed(structured(), diagnostics.clone())
        .await
        .unwrap();
    assert!(started.elapsed() >= Duration::from_millis(1400));
    let detail = serde_json::to_value(diagnostics.snapshot()).unwrap();
    assert_eq!(detail["attempts"][0]["http_status"], 429);
    assert_eq!(detail["attempts"][0]["retry_in_ms"], 1400);
    assert_eq!(detail["attempts"][1]["http_status"], 200);
    assert_eq!(requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn a_resend_the_call_deadline_cannot_fit_is_never_sent() {
    for status in [429, 503] {
        let mut busy = Reply::error(status, "busy");
        busy.retry_after = Some("5");
        let (url, requests) = server(vec![
            busy,
            Reply::json(200, text(r#"{"entities":["otter"]}"#, "end_turn")),
        ])
        .await;
        let mut request = structured();
        request.timeout = Duration::from_secs(2);
        let started = std::time::Instant::now();
        let refused = client(&url, "fake-key").complete(request).await;
        assert!(
            refused.is_err(),
            "{status}: the resend would end past the deadline"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{status}: waited past the deadline"
        );
        assert_eq!(requests.lock().unwrap().len(), 1, "{status}");
    }
}

#[tokio::test]
async fn streaming_error_events_participate_in_transport_retry() {
    let fault = json!({"type":"error","error":{"type":"overloaded_error","message":"busy"}});
    let valid = [start(), stop("max_tokens"), json!({"type":"message_stop"})];
    let (url, requests) = server(vec![Reply::sse(sse(&[fault])), Reply::sse(sse(&valid))]).await;
    let mut request = structured();
    request.max_tokens += 1;
    let error = client(&url, "fake-key")
        .complete(request)
        .await
        .unwrap_err();
    assert!(matches!(error, LlmError::BudgetExhausted { .. }));
    assert_eq!(requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn read_idle_defaults_to_150_seconds_and_can_interrupt_an_unfinished_event() {
    assert_eq!(READ_IDLE.duration(), Duration::from_secs(150));
    let mut stalled = Reply::sse(sse(&[start()]));
    stalled.stall = Some(Duration::from_secs(2));
    let (url, _) = server(vec![stalled]).await;
    let response = crate::egress::client().get(url).send().await.unwrap();
    assert!(matches!(
        stream::read(response, ReadIdle::new(Duration::from_millis(50)), |_| {}).await,
        Err(LlmError::Timeout)
    ));
}

#[tokio::test]
async fn grammar_fallback_uses_the_original_call_deadline() {
    let mut stalled = Reply::json(200, text(r#"{"entities":["otter"]}"#, "end_turn"));
    stalled.stall = Some(Duration::from_secs(3));
    let (url, requests) = server(vec![Reply::error(400, GRAMMAR), stalled]).await;
    let mut request = structured();
    request.timeout = Duration::from_millis(250);
    assert!(matches!(
        client(&url, "fake-key").complete(request).await,
        Err(LlmError::Timeout)
    ));
    assert_eq!(requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn model_cap_is_loaded_once_and_shared_across_clients() {
    let output = || Reply::json(200, text(r#"{"entities":["otter"]}"#, "end_turn"));
    let (url, requests) = server(vec![
        Reply::json(200, json!({"max_tokens":8000})),
        output(),
        output(),
    ])
    .await;
    let mut request = structured();
    request.max_tokens = 0;
    let pool = crate::ClientPool::new(1, 2, 1, 1 << 20, Duration::from_secs(60));
    let make_client = |key, scope| {
        pool.client_for(crate::Provider::Anthropic, &url, MODEL, key, scope)
            .unwrap()
    };
    let first = make_client("fake-key-a", crate::CredentialScope::from_identifier("a"));
    let second = make_client("fake-key-b", crate::CredentialScope::from_identifier("b"));
    let (a, b) = tokio::join!(first.complete(request.clone()), second.complete(request));
    assert!(a.is_ok() && b.is_ok(), "{a:?} {b:?}");
    let seen = requests.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(
        seen[0].request_line,
        format!("get /v1/models/{MODEL} http/1.1")
    );
    for sent in &seen[1..] {
        assert_eq!(sent.body["max_tokens"], 8000);
        assert_eq!(sent.body["stream"], false);
    }
}

#[tokio::test]
async fn config_overrides_budget_and_effort_without_a_model_lookup() {
    let (url, requests) = server(vec![Reply::json(
        200,
        text(r#"{"entities":["otter"]}"#, "end_turn"),
    )])
    .await;
    let config = AnthropicConfig {
        effort: Some(AnthropicEffort::Low),
        max_tokens: NonZeroU32::new(7000),
    };
    let client = AnthropicClient::over_with_config(
        crate::egress::client(),
        crate::providers::limiter::CallAdmission::standalone(
            Arc::new(TenantGate::new(1, 1 << 20)),
            crate::router::PROVIDER_ANTHROPIC,
            MODEL,
        ),
        MODEL,
        "fake-key",
        url,
        config,
    )
    .unwrap();
    let mut request = structured();
    request.max_tokens = 0;
    client.complete(request).await.unwrap();
    let seen = requests.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].body["max_tokens"], 7000);
    assert_eq!(seen[0].body["output_config"]["effort"], "low");
}

#[tokio::test]
async fn egress_checks_precede_model_lookup() {
    let error = client("http://169.254.169.254/v1", "fake-key")
        .complete(LlmRequest::new(MODEL, "test"))
        .await
        .unwrap_err();
    assert!(matches!(error, LlmError::EgressRefused { .. }));
}

#[test]
fn repair_preserves_valid_strings_and_removes_synthetic_nulls() {
    let original = json!({
        "type":"object",
        "properties":{
            "payload":{"anyOf":[
                {"type":"object","properties":{"value":{"type":"integer"}},"required":["value"]},
                {"type":"string"}
            ]},
            "optional":{"type":"string"},
            "required":{"type":"array","items":{"type":"integer"}}
        },
        "required":["payload","required"]
    });
    let validator = schema::compile(&original).unwrap();
    let mut document = json!({"payload":"{\"value\":1}","optional":null,"required":"[1,2]"});
    let diagnostics = ProviderCallDiagnostics::new("");
    schema::validate(&validator, &mut document, true, Some(&diagnostics)).unwrap();
    assert_eq!(
        document,
        json!({"payload":"{\"value\":1}","required":[1,2]})
    );
    let detail = serde_json::to_value(diagnostics.snapshot()).unwrap();
    assert_eq!(detail["repairs"].as_array().unwrap().len(), 2);
    assert!(detail["repairs"].as_array().unwrap().contains(&json!({
        "path":"/optional","kind":"omitted_null_placeholder"
    })));
}

/// The documented spend-cap 429 carries no `retry-after` and fails until the
/// month turns: the call fails at once as exhausted, and the key refuses the
/// next call without sending it.
#[tokio::test]
async fn a_spend_cap_fails_the_call_and_the_key_stops_sending() {
    let spend_cap = Reply::json(
        429,
        json!({"type":"error","error":{"type":"rate_limit_error",
            "message":"You have reached your API usage limits",
            "details":{"error_code":"enforced_spend_limit_reached"}}}),
    );
    let (url, requests) = server(vec![spend_cap]).await;
    let client = client(&url, "fake-key");
    let started = std::time::Instant::now();
    let error = client.complete(structured()).await.unwrap_err();
    assert!(matches!(error, LlmError::QuotaExhausted), "{error:?}");
    assert!(
        started.elapsed() < Duration::from_millis(900),
        "a spend cap is not retried"
    );
    let again = client.complete(structured()).await.unwrap_err();
    assert!(matches!(again, LlmError::QuotaExhausted), "{again:?}");
    assert_eq!(
        requests.lock().unwrap().len(),
        1,
        "a spend-capped key sends nothing more"
    );
}

/// A ramp refusal is retried after the wait it names, and halves the key's
/// window so the retry is not one of another burst.
#[tokio::test]
async fn a_ramp_refusal_is_retried_after_its_wait_and_shrinks_the_window() {
    let mut ramp = Reply::json(
        429,
        json!({"type":"error","error":{"type":"rate_limit_error","message":"ramp",
            "details":{"error_code":"ramp_limit_exceeded"}}}),
    );
    ramp.retry_after = Some("1");
    let (url, requests) = server(vec![
        ramp,
        Reply::json(200, text(r#"{"entities":["otter"]}"#, "end_turn")),
    ])
    .await;
    let client = client(&url, "fake-key");
    assert_eq!(client.call_window().map(|w| w.window), Some(4));
    client.complete(structured()).await.unwrap();
    assert_eq!(requests.lock().unwrap().len(), 2);
    assert_eq!(client.call_window().map(|w| w.window), Some(2));
}
