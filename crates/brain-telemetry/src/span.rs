#[cfg(feature = "telemetry")]
use brain_protocol::receipt::Receipt;
use brain_protocol::{envelope::ServerRequestId, receipt::Stage};

#[derive(Clone, Copy, Debug)]
pub struct SpanRecord {
    trace_id: [u8; 16],
    parent_span_id: Option<[u8; 8]>,
    server_request_id: ServerRequestId,
    op: u16,
    start_unix_ns: u64,
    stages_us: [Option<u64>; Stage::COUNT],
    total_us: u64,
}

impl SpanRecord {
    /// Build the sampled span from the receipt's request identity and timings.
    #[cfg(feature = "telemetry")]
    #[must_use]
    pub fn from_receipt(
        receipt: &Receipt,
        trace_id: [u8; 16],
        parent_span_id: Option<[u8; 8]>,
        end_unix_ns: u64,
    ) -> Self {
        let mut stages_us = [None; Stage::COUNT];
        for (stage, timing) in receipt.stages_us.iter() {
            stages_us[stage] = Some(timing);
        }
        Self {
            trace_id,
            parent_span_id,
            server_request_id: receipt.server_request_id,
            op: receipt.op,
            start_unix_ns: end_unix_ns.saturating_sub(receipt.total_us.saturating_mul(1000)),
            stages_us,
            total_us: receipt.total_us,
        }
    }

    #[must_use]
    pub fn trace_id(&self) -> [u8; 16] {
        self.trace_id
    }

    #[must_use]
    pub fn parent_span_id(&self) -> Option<[u8; 8]> {
        self.parent_span_id
    }

    #[must_use]
    pub fn server_request_id(&self) -> ServerRequestId {
        self.server_request_id
    }

    #[must_use]
    pub fn op(&self) -> u16 {
        self.op
    }

    #[must_use]
    pub fn start_unix_ns(&self) -> u64 {
        self.start_unix_ns
    }

    #[must_use]
    pub fn stages_us(&self) -> [Option<u64>; Stage::COUNT] {
        self.stages_us
    }

    #[must_use]
    pub fn total_us(&self) -> u64 {
        self.total_us
    }

    /// Derive span ids from the full request identity and the stage code.
    #[must_use]
    pub fn span_id(&self, stage: Option<Stage>) -> [u8; 8] {
        let mut input = [0; 17];
        input[..16].copy_from_slice(&self.server_request_id.0.to_be_bytes());
        input[16] = stage.map_or(0, |stage| stage as u8 + 1);
        let hash = blake3::hash(&input);
        let (first, _) = hash
            .as_bytes()
            .split_first_chunk::<8>()
            .expect("hash is 32 bytes");
        if *first == [0; 8] {
            1u64.to_be_bytes()
        } else {
            *first
        }
    }
}
