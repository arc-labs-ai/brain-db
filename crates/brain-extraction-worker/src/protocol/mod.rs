use std::io::{self, Cursor};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const MAX_FRAME: usize = 2 * 1024 * 1024;
const MAX_LABELS: usize = 256;
const MAX_LABEL_BYTES: usize = 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub batch_id: u64,
    pub model: String,
    pub labels: Vec<String>,
    pub threshold: f32,
    pub items: Vec<Input>,
}

impl Request {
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
        if self.labels.len() > MAX_LABELS
            || self
                .labels
                .iter()
                .any(|label| label.trim().is_empty() || label.len() > MAX_LABEL_BYTES)
        {
            return Err(Failure::bad_request("invalid labels"));
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
pub struct Input {
    #[serde(with = "serde_bytes")]
    pub memory_id: [u8; 16],
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct Output {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    #[serde(flatten)]
    result: ItemResult,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum ItemResult {
    Spans(Vec<Span>),
    Err(Failure),
}

impl Output {
    pub fn new(memory_id: [u8; 16], spans: Vec<Span>) -> Self {
        Self {
            memory_id,
            result: ItemResult::Spans(spans),
        }
    }

    pub fn refused(memory_id: [u8; 16]) -> Self {
        Self {
            memory_id,
            result: ItemResult::Err(Failure {
                code: Code::MemoryLimit,
                retryable: true,
                message: "one classifier window exceeds its activation budget",
                cause: None,
            }),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Span {
    pub start: u32,
    pub end: u32,
    pub label: String,
    pub score: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Code {
    Overloaded,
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
            request: Request {
                batch_id,
                model: crate::model::ModelSelection::default().name().into(),
                labels: vec!["organization".into()],
                threshold: 0.5,
                items: vec![Input {
                    memory_id: [23; 16],
                    text: "東京".into(),
                }],
            },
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
        let request = Request {
            batch_id: u64::MAX,
            model: crate::model::ModelSelection::default().name().into(),
            labels: vec!["organization".into()],
            threshold: 0.5,
            items: vec![Input {
                memory_id: [23; 16],
                text: "東京".into(),
            }],
        };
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
        let response = Response::new(
            decoded.batch_id,
            Ok(vec![Output::new(decoded.items[0].memory_id, vec![])]),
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
        let id = lookup(&items.as_array().expect("items")[0], "memory_id");
        assert_eq!(id.as_bytes().expect("CBOR bytes"), &[23; 16]);
    }
}
