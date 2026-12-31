use tokio::time::{self, Instant};

use crate::error::LlmError;
use crate::provider_http::ReadIdle;

#[derive(Default)]
struct Frame {
    line: Vec<u8>,
    data: Vec<u8>,
}

impl Frame {
    fn line(&mut self, fragment: &[u8], terminated: bool) -> bool {
        self.line.extend_from_slice(fragment);
        if !terminated {
            return false;
        }
        let line = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
        let complete = line.is_empty();
        if let Some(value) = line.strip_prefix(b"data:") {
            if !self.data.is_empty() {
                self.data.push(b'\n');
            }
            self.data
                .extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
        }
        self.line.clear();
        complete
    }
}

pub async fn read<T>(
    mut response: reqwest::Response,
    idle: ReadIdle,
    limit: usize,
    mut received: impl FnMut(usize),
    mut event: impl FnMut(&[u8]) -> Result<Option<T>, LlmError>,
) -> Result<T, LlmError> {
    let mut frame = Frame::default();
    let mut remaining = limit;
    let mut deadline = Instant::now() + idle.duration();
    loop {
        let bytes = time::timeout_at(deadline, idle.read(response.chunk()))
            .await
            .map_err(|_| LlmError::Timeout)??
            .ok_or(LlmError::StreamInterrupted)?;
        received(bytes.len());
        remaining =
            remaining
                .checked_sub(bytes.len())
                .ok_or_else(|| LlmError::OutputDecodeFailed {
                    reason: "provider SSE response exceeded the body limit".into(),
                })?;
        for part in bytes.split_inclusive(|byte| *byte == b'\n') {
            let line = part.strip_suffix(b"\n");
            if frame.line(line.unwrap_or(part), line.is_some()) {
                if !frame.data.is_empty() {
                    if let Some(output) = event(&frame.data)? {
                        return Ok(output);
                    }
                    frame.data.clear();
                }
                deadline = Instant::now() + idle.duration();
            }
        }
    }
}
