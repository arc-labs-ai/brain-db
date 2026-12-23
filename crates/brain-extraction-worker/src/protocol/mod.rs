use std::collections::BTreeSet;
use std::io::{self, Cursor};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub use brain_core::extraction_worker::MAX_FRAME;
use brain_core::extraction_worker::{MAX_BATCH_LABELS, MAX_MEMORY_LABELS};
const MAX_LABEL_BYTES: usize = 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub batch_id: u64,
    pub model: String,
    pub threshold: f32,
    pub timeout_ms: u32,
    pub items: Vec<Input>,
    #[serde(skip, default = "Instant::now")]
    received_at: Instant,
}

impl Request {
    pub fn deadline(&self) -> Instant {
        self.received_at + Duration::from_millis(u64::from(self.timeout_ms))
    }

    pub fn validate_for(&self, model: &str, batch_max: usize) -> Result<(), Failure> {
        if self.model != model {
            return Err(Failure::bad_request(
                "model does not match the configured extraction model",
            ));
        }
        if self.items.is_empty() || self.items.len() > batch_max {
            return Err(Failure::bad_request("invalid batch size"));
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(Failure::bad_request("invalid threshold"));
        }
        let mut memory_ids = BTreeSet::new();
        let mut remaining = MAX_BATCH_LABELS;
        for item in &self.items {
            if !memory_ids.insert(item.memory_id) {
                return Err(Failure::bad_request("duplicate memory ID"));
            }
            remaining = remaining
                .checked_sub(item.validate_groups()?)
                .ok_or_else(|| Failure::bad_request("batch label groups exceed limit"))?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn fixture(batch_id: u64, model: String, items: Vec<Input>) -> Self {
        Self {
            batch_id,
            model,
            threshold: 0.75,
            timeout_ms: 5_000,
            items,
            received_at: Instant::now(),
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    #[serde(with = "serde_bytes")]
    pub memory_id: [u8; 16],
    pub text: String,
    pub groups: Vec<LabelGroup>,
}

impl Input {
    fn validate_groups(&self) -> Result<usize, Failure> {
        if self.groups.len() > MAX_MEMORY_LABELS {
            return Err(Failure::bad_request("memory label groups exceed limit"));
        }
        let mut group_ids = BTreeSet::new();
        let mut label_ids = BTreeSet::new();
        let mut work = 0;
        for group in &self.groups {
            if !group_ids.insert(group.group_id) {
                return Err(Failure::bad_request("duplicate label group ID"));
            }
            work += group.labels.len().max(1);
            if work > MAX_MEMORY_LABELS {
                return Err(Failure::bad_request("memory labels exceed limit"));
            }
            for label in &group.labels {
                if !label_ids.insert(label.label_id) {
                    return Err(Failure::bad_request("duplicate detection label ID"));
                }
            }
        }
        Ok(work)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LabelGroup {
    pub group_id: u16,
    pub labels: Vec<Label>,
}

impl LabelGroup {
    pub fn validate_prompts(&self) -> Result<(), Failure> {
        if self.labels.is_empty()
            || self
                .labels
                .iter()
                .any(|label| label.prompt.trim().is_empty() || label.prompt.len() > MAX_LABEL_BYTES)
        {
            return Err(Failure::bad_request("invalid label group prompts"));
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Label {
    pub label_id: u16,
    pub prompt: String,
}

#[derive(Debug, Serialize)]
pub struct Output {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    groups: Vec<GroupOutput>,
}

impl Output {
    pub fn new(memory_id: [u8; 16], groups: Vec<GroupOutput>) -> Self {
        Self { memory_id, groups }
    }
}

#[derive(Debug, Serialize)]
pub struct GroupOutput {
    group_id: u16,
    #[serde(flatten)]
    result: GroupResult,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum GroupResult {
    Spans(Vec<Span>),
    Err(Failure),
}

impl GroupOutput {
    pub fn new(group_id: u16, result: Result<Vec<Span>, Failure>) -> Self {
        let result = match result {
            Ok(spans) => GroupResult::Spans(spans),
            Err(error) => GroupResult::Err(error),
        };
        Self { group_id, result }
    }
}

#[derive(Debug, Serialize)]
pub struct Span {
    pub start: u32,
    pub end: u32,
    pub label_id: u16,
    pub score: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Code {
    Overloaded,
    Deadline,
    MemoryLimit,
    BadRequest,
    Internal,
    ModelUnavailable,
}

#[derive(Debug, Serialize)]
pub struct ModelLoadCause {
    pub path: String,
    pub errno: Option<i32>,
}

#[derive(Debug, Serialize)]
pub struct Failure {
    code: Code,
    retryable: bool,
    message: &'static str,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_cause"
    )]
    cause: Option<Arc<ModelLoadCause>>,
}

fn serialize_cause<S: serde::Serializer>(
    cause: &Option<Arc<ModelLoadCause>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    cause.as_deref().serialize(serializer)
}

impl Failure {
    pub fn check_deadline(deadline: Instant) -> Result<(), Self> {
        if Instant::now() >= deadline {
            return Err(Self::deadline());
        }
        Ok(())
    }

    pub fn deadline() -> Self {
        Self {
            code: Code::Deadline,
            retryable: true,
            message: "worker deadline elapsed",
            cause: None,
        }
    }

    pub fn window_memory_limit() -> Self {
        Self {
            code: Code::MemoryLimit,
            retryable: true,
            message: "one classifier window exceeds its activation budget",
            cause: None,
        }
    }

    pub fn model_unavailable(cause: Arc<ModelLoadCause>) -> Self {
        Self {
            code: Code::ModelUnavailable,
            retryable: false,
            message: "worker model load failed",
            cause: Some(cause),
        }
    }

    pub fn overloaded() -> Self {
        Self {
            code: Code::Overloaded,
            retryable: true,
            message: "worker is busy",
            cause: None,
        }
    }

    pub fn memory_limit() -> Self {
        Self {
            code: Code::MemoryLimit,
            retryable: true,
            message: "worker RSS exceeds its budget",
            cause: None,
        }
    }

    pub fn bad_request(message: &'static str) -> Self {
        Self {
            code: Code::BadRequest,
            retryable: false,
            message,
            cause: None,
        }
    }

    pub fn internal() -> Self {
        Self {
            code: Code::Internal,
            retryable: true,
            message: "classifier failed",
            cause: None,
        }
    }
}

#[derive(Serialize)]
pub struct Response {
    batch_id: u64,
    #[serde(flatten)]
    result: Outcome,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Ok { items: Vec<Output> },
    Err(Failure),
}

impl Response {
    pub fn new(batch_id: u64, result: Result<Vec<Output>, Failure>) -> Self {
        let result = match result {
            Ok(items) => Outcome::Ok { items },
            Err(error) => Outcome::Err(error),
        };
        Self { batch_id, result }
    }
}

pub enum Frame {
    Ping,
    Request(Request),
    Invalid { batch_id: u64 },
}

pub async fn read_frame(reader: &mut (impl AsyncRead + Unpin)) -> io::Result<Option<Frame>> {
    let mut header = [0; 4];
    if reader.read(&mut header[..1]).await? == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut header[1..]).await?;
    let len = u32::from_be_bytes(header) as usize;
    if len == 0 {
        return Ok(Some(Frame::Ping));
    }
    if len > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "frame exceeds limit",
        ));
    }
    let mut bytes = vec![0; len];
    reader.read_exact(&mut bytes).await?;
    let mut body = Cursor::new(&bytes);
    if let Ok(request) = ciborium::from_reader(&mut body) {
        if body.position() == len as u64 {
            return Ok(Some(Frame::Request(request)));
        }
    }
    // A malformed request can still have a usable correlation ID.
    #[derive(Deserialize)]
    struct Correlation {
        batch_id: u64,
    }
    let batch_id = match ciborium::from_reader::<Correlation, _>(&bytes[..]) {
        Ok(correlation) => correlation.batch_id,
        Err(_) => 0,
    };
    Ok(Some(Frame::Invalid { batch_id }))
}

pub async fn write_frame(
    writer: &mut (impl AsyncWrite + Unpin),
    response: &Response,
) -> io::Result<()> {
    let mut bytes = Vec::new();
    ciborium::into_writer(response, &mut bytes).map_err(io::Error::other)?;
    if bytes.len() > MAX_FRAME {
        bytes.clear();
        let refusal = Response::new(
            response.batch_id,
            Err(Failure::bad_request("predictions exceed the frame limit")),
        );
        ciborium::into_writer(&refusal, &mut bytes).map_err(io::Error::other)?;
    }
    let len = u32::try_from(bytes.len()).map_err(io::Error::other)?;
    writer.write_all(&len.to_be_bytes()).await?;
    writer.write_all(&bytes).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grouped_request(batch_id: u64) -> Request {
        Request::fixture(
            batch_id,
            crate::model::ModelSelection::default().name().into(),
            vec![Input {
                memory_id: [23; 16],
                text: "東京".into(),
                groups: vec![
                    LabelGroup {
                        group_id: 4,
                        labels: vec![Label {
                            label_id: 10,
                            prompt: "organization".into(),
                        }],
                    },
                    LabelGroup {
                        group_id: 8,
                        labels: vec![Label {
                            label_id: 11,
                            prompt: "place".into(),
                        }],
                    },
                ],
            }],
        )
    }

    #[tokio::test]
    async fn foreign_request_field_is_refused() {
        #[derive(Serialize)]
        struct ForeignRequest {
            #[serde(flatten)]
            request: Request,
            foreign: bool,
        }

        let batch_id = 42;
        let request = ForeignRequest {
            request: grouped_request(batch_id),
            foreign: true,
        };
        let mut body = Vec::new();
        ciborium::into_writer(&request, &mut body).expect("serialize request");
        let mut bytes = (body.len() as u32).to_be_bytes().to_vec();
        bytes.extend(body);
        assert!(matches!(
            read_frame(&mut bytes.as_slice()).await.expect("read frame"),
            Some(Frame::Invalid { batch_id: id }) if id == batch_id
        ));
    }

    #[tokio::test]
    async fn frame_encode_decode() {
        let request = grouped_request(u64::MAX);
        let mut body = Vec::new();
        ciborium::into_writer(&request, &mut body).expect("serialize request");
        let mut bytes = (body.len() as u32).to_be_bytes().to_vec();
        bytes.extend(body);
        let Some(Frame::Request(decoded)) =
            read_frame(&mut bytes.as_slice()).await.expect("read frame")
        else {
            panic!("expected request");
        };
        assert_eq!(decoded.batch_id, request.batch_id);
        assert_eq!(decoded.items[0].memory_id, request.items[0].memory_id);
        assert_eq!(decoded.items[0].text, request.items[0].text);
        assert_eq!(decoded.timeout_ms, request.timeout_ms);
        assert_eq!(decoded.items[0].groups[1].group_id, 8);
        assert_eq!(decoded.items[0].groups[1].labels[0].label_id, 11);
        let response = Response::new(
            decoded.batch_id,
            Ok(vec![Output::new(
                decoded.items[0].memory_id,
                vec![
                    GroupOutput::new(4, Ok(Vec::new())),
                    GroupOutput::new(8, Err(Failure::window_memory_limit())),
                ],
            )]),
        );
        let mut wire = Vec::new();
        write_frame(&mut wire, &response)
            .await
            .expect("encode response");
        assert_eq!(
            u32::from_be_bytes(wire[..4].try_into().expect("length")) as usize,
            wire.len() - 4
        );
        let decoded: ciborium::Value = ciborium::from_reader(&wire[4..]).expect("decode response");
        let lookup = |value: &ciborium::Value, name| {
            value
                .as_map()
                .expect("map")
                .iter()
                .find(|(key, _)| key.as_text() == Some(name))
                .expect("field")
                .1
                .clone()
        };
        let items = lookup(&lookup(&decoded, "ok"), "items");
        let item = &items.as_array().expect("items")[0];
        let id = lookup(item, "memory_id");
        assert_eq!(id.as_bytes().expect("CBOR bytes"), &[23; 16]);
        let groups = lookup(item, "groups");
        let groups = groups.as_array().expect("groups");
        assert!(lookup(&groups[0], "spans").as_array().unwrap().is_empty());
        assert_eq!(
            lookup(&lookup(&groups[1], "err"), "code").as_text(),
            Some("memory_limit")
        );
    }
}
