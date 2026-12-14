use brain_core::nodes::assertion::{Assertion, SlotRole};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, AdmitFailure, AdmitReceiptRow, AdmitRows,
    AssertionSetRows, ComposeDisposition, ComposeFailure, ComposeReason, ComposeReceiptRow,
    ComposeRows, ComposeWindowFailure, DerivationError, DerivationGeneration, DerivationKey,
    DerivationReceipt, DetectFailure, DetectFindings, DetectedSpan, DetectionLabelId,
    DowngradeReason, SchemaGenerationId, SlotDowngrade, SpanId, StageState, TimeRejectionPath,
    MAX_COMPOSE_WINDOWS, MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS, MAX_SLOT_DOWNGRADES,
};
use brain_core::time::{Span, SpanError};

use super::{is_tenant_memory, Reader, WalPayloadError, MAX_DERIVATION_RECORD_BYTES};

// The four-byte prefix is the reserved system namespace, which cannot
// begin an unversioned assertion set keyed by a tenant memory.
const ASSERTION_SET_FORMAT: [u8; 5] = [0, 0, 0, 0, 1];

const MAX_RECEIPT_ROWS: usize = 2 * MAX_DETECTED_SPANS
    + 2 * MAX_DERIVATION_CANDIDATES
    + MAX_SLOT_DOWNGRADES
    + MAX_COMPOSE_WINDOWS;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AssertionSetCodecLimits {
    pub max_assertions: usize,
    pub max_receipt_rows: usize,
    pub max_bytes: usize,
}

impl AssertionSetCodecLimits {
    fn capped(self) -> Self {
        Self {
            max_assertions: self.max_assertions.min(MAX_DERIVATION_CANDIDATES),
            max_receipt_rows: self.max_receipt_rows.min(MAX_RECEIPT_ROWS),
            max_bytes: self.max_bytes.min(MAX_DERIVATION_RECORD_BYTES),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AssertionSetCodecError {
    #[error("unsupported assertion set format")]
    Format,
    #[error("assertion set exceeds its {0}-byte limit")]
    ByteLimit(usize),
    #[error("{section} count {count} exceeds its limit of {limit}")]
    Count {
        section: &'static str,
        count: usize,
        limit: usize,
    },
    #[error("assertion set requires a tenant memory")]
    Scope,
    #[error("assertion set {0} are unordered or duplicated")]
    Order(&'static str),
    #[error("invalid {section} tag {tag} in assertion set")]
    Tag { section: &'static str, tag: u8 },
    #[error("trailing bytes in assertion set {0}")]
    TrailingBytes(&'static str),
    #[error("invalid assertion set bytes: {0}")]
    Read(#[from] WalPayloadError),
    #[error("invalid finding span: {0}")]
    Span(#[from] SpanError),
    #[error("invalid assertion set domain data: {0}")]
    Domain(#[from] DerivationError),
    #[error("invalid assertion row: {0}")]
    Row(String),
}

type CodecResult<T> = Result<T, AssertionSetCodecError>;

pub fn encode_assertion_set_rows(
    rows: &AssertionSetRows,
    limits: AssertionSetCodecLimits,
) -> Result<Vec<u8>, AssertionSetCodecError> {
    let limits = limits.capped();
    let key = rows.key();
    if !is_tenant_memory(key.memory_id()) {
        return Err(AssertionSetCodecError::Scope);
    }
    let assertions = rows.assertions();
    check_count("assertions", assertions.len(), limits.max_assertions)?;
    let receipt = ReceiptRows::new(rows.receipt(), limits.max_receipt_rows)?;

    let mut out = Writer {
        bytes: Vec::new(),
        max: limits.max_bytes,
    };
    out.put(&ASSERTION_SET_FORMAT)?;
    out.put(&key.memory_id().to_be_bytes())?;
    out.put(&key.generation().get().to_le_bytes())?;
    out.put(&rows.source_revision().to_le_bytes())?;
    out.put(rows.schema_generation_id().as_bytes())?;
    out.count(assertions.len())?;
    for assertion in assertions {
        out.section(|out| row::encode(assertion, out))?;
    }
    out.section(|out| receipt.encode(out))?;
    Ok(out.bytes)
}

pub fn decode_assertion_set_rows(
    bytes: &[u8],
    limits: AssertionSetCodecLimits,
) -> Result<AssertionSetRows, AssertionSetCodecError> {
    let limits = limits.capped();
    if bytes.len() > limits.max_bytes {
        return Err(AssertionSetCodecError::ByteLimit(limits.max_bytes));
    }
    let mut r = Reader::new(bytes);
    if r.take(ASSERTION_SET_FORMAT.len())? != ASSERTION_SET_FORMAT {
        return Err(AssertionSetCodecError::Format);
    }
    let memory_id = r.memory_id()?;
    if !is_tenant_memory(memory_id) {
        return Err(AssertionSetCodecError::Scope);
    }
    let generation = DerivationGeneration::new(r.u64_le()?)?;
    let key = DerivationKey::new(memory_id, generation)?;
    let source_revision = r.u64_le()?;
    if source_revision == 0 {
        return Err(DerivationError::ZeroSourceRevision.into());
    }
    let schema = SchemaGenerationId::from_bytes(r.array32()?);
    let assertions = read_rows(&mut r, "assertions", limits.max_assertions, 4, |r| {
        row::decode(read_section(r)?)
    })?;
    check_order("assertions", &assertions, Assertion::local_id)?;
    let receipt = decode_receipt(read_section(&mut r)?, key, limits.max_receipt_rows)?;
    if !r.is_at_end() {
        return Err(AssertionSetCodecError::TrailingBytes("body"));
    }
    Ok(AssertionSetRows::new(
        key,
        source_revision,
        schema,
        assertions,
        receipt,
    )?)
}

struct Writer {
    bytes: Vec<u8>,
    max: usize,
}

impl Writer {
    fn put(&mut self, bytes: &[u8]) -> CodecResult<()> {
        if bytes.len() > self.max - self.bytes.len() {
            return Err(AssertionSetCodecError::ByteLimit(self.max));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    fn byte(&mut self, byte: u8) -> CodecResult<()> {
        self.put(&[byte])
    }

    fn count(&mut self, count: usize) -> CodecResult<()> {
        let count =
            u32::try_from(count).map_err(|_| AssertionSetCodecError::ByteLimit(self.max))?;
        self.put(&count.to_le_bytes())
    }

    fn section(&mut self, encode: impl FnOnce(&mut Self) -> CodecResult<()>) -> CodecResult<()> {
        let at = self.bytes.len();
        self.put(&[0; 4])?;
        encode(self)?;
        let len = (self.bytes.len() - at - 4) as u32;
        self.bytes[at..at + 4].copy_from_slice(&len.to_le_bytes());
        Ok(())
    }
}

fn read_section<'a>(r: &mut Reader<'a>) -> CodecResult<&'a [u8]> {
    let len = r.u32_le()? as usize;
    Ok(r.take(len)?)
}

fn check_count(section: &'static str, count: usize, limit: usize) -> CodecResult<()> {
    if count > limit {
        return Err(AssertionSetCodecError::Count {
            section,
            count,
            limit,
        });
    }
    Ok(())
}

fn check_order<T, K: Ord>(
    section: &'static str,
    rows: &[T],
    key: impl Fn(&T) -> K,
) -> CodecResult<()> {
    if rows.windows(2).any(|pair| key(&pair[0]) >= key(&pair[1])) {
        return Err(AssertionSetCodecError::Order(section));
    }
    Ok(())
}

fn read_rows<T>(
    r: &mut Reader<'_>,
    section: &'static str,
    limit: usize,
    min_width: usize,
    mut read: impl FnMut(&mut Reader<'_>) -> CodecResult<T>,
) -> CodecResult<Vec<T>> {
    let count = r.u32_le()? as usize;
    check_count(section, count, limit.min(r.remaining() / min_width))?;
    (0..count).map(|_| read(r)).collect()
}

struct ReceiptRows<'a> {
    findings: &'a [DetectedSpan],
    compose: &'a ComposeRows,
    admit: &'a AdmitRows,
}

impl<'a> ReceiptRows<'a> {
    fn new(receipt: &'a DerivationReceipt, limit: usize) -> CodecResult<Self> {
        let (
            StageState::Completed(detect),
            StageState::Completed(compose),
            StageState::Completed(admit),
        ) = (receipt.detect(), receipt.compose(), receipt.admit())
        else {
            return Err(DerivationError::IncompleteReceipt.into());
        };
        let findings = detect.as_slice();
        let count = findings.len()
            + compose.used().len()
            + compose.unused().len()
            + compose.outcomes().len()
            + compose.window_failures().len()
            + admit.outcomes().len()
            + admit.downgrades().len();
        check_count("receipt rows", count, limit)?;
        Ok(Self {
            findings,
            compose,
            admit,
        })
    }

    fn encode(&self, out: &mut Writer) -> CodecResult<()> {
        encode_findings(self.findings, out)?;
        encode_compose(self.compose, out)?;
        out.count(self.admit.outcomes().len())?;
        for row in self.admit.outcomes() {
            out.put(&row.ordinal.to_le_bytes())?;
            match row.disposition {
                // Admitted IDs are the set key and the candidate ordinal.
                AdmissionDisposition::Admitted(_) => out.byte(0)?,
                AdmissionDisposition::Dropped(reason) => {
                    out.put(&[1, admission_tag(reason)])?;
                    if let AdmissionReason::ComposeRejected(reason) = reason {
                        write_compose_reason(out, reason)?;
                    }
                }
            }
        }
        out.count(self.admit.downgrades().len())?;
        for row in self.admit.downgrades() {
            out.put(&row.ordinal.to_le_bytes())?;
            out.put(&row.role.ordinal().to_le_bytes())?;
            out.byte(downgrade_tag(row.reason))?;
        }
        encode_window_failures(self.compose.window_failures(), out)
    }
}

fn encode_findings(findings: &[DetectedSpan], out: &mut Writer) -> CodecResult<()> {
    out.count(findings.len())?;
    for finding in findings {
        // Finding IDs are their positions in the ordered findings.
        out.put(&finding.label.0.to_le_bytes())?;
        out.put(&finding.span.start().to_le_bytes())?;
        out.put(&finding.span.end().to_le_bytes())?;
        out.put(&finding.score.to_le_bytes())?;
    }
    Ok(())
}

fn encode_compose(compose: &ComposeRows, out: &mut Writer) -> CodecResult<()> {
    for ids in [compose.used(), compose.unused()] {
        out.count(ids.len())?;
        for id in ids {
            out.put(&id.0.to_le_bytes())?;
        }
    }
    out.count(compose.outcomes().len())?;
    for row in compose.outcomes() {
        out.put(&row.ordinal.to_le_bytes())?;
        match row.outcome {
            ComposeDisposition::Decoded => out.byte(0)?,
            ComposeDisposition::Rejected(reason) => {
                out.byte(1)?;
                write_compose_reason(out, reason)?;
            }
        }
    }
    Ok(())
}

fn encode_window_failures(failures: &[ComposeWindowFailure], out: &mut Writer) -> CodecResult<()> {
    if !failures.is_empty() {
        out.count(failures.len())?;
        for failure in failures {
            out.put(&failure.window.to_le_bytes())?;
            out.put(&failure.span.start().to_le_bytes())?;
            out.put(&failure.span.end().to_le_bytes())?;
            out.byte(compose_failure_tag(failure.reason))?;
        }
    }
    Ok(())
}

struct ReceiptReader<'a> {
    bytes: Reader<'a>,
    remaining_rows: usize,
}

impl ReceiptReader<'_> {
    fn window_failures(&mut self) -> CodecResult<Box<[ComposeWindowFailure]>> {
        if self.bytes.is_at_end() {
            return Ok(Box::default());
        }
        let failures = self.rows("compose window failures", MAX_COMPOSE_WINDOWS, 13, |r| {
            Ok(ComposeWindowFailure {
                window: r.u32_le()?,
                span: Span::new(r.u32_le()?, r.u32_le()?)?,
                reason: read_compose_failure(r)?,
            })
        })?;
        if failures.is_empty() {
            return Err(AssertionSetCodecError::TrailingBytes("receipt"));
        }
        Ok(failures.into_boxed_slice())
    }

    fn rows<T>(
        &mut self,
        section: &'static str,
        max_rows: usize,
        min_width: usize,
        read: impl FnMut(&mut Reader<'_>) -> CodecResult<T>,
    ) -> CodecResult<Vec<T>> {
        let rows = read_rows(
            &mut self.bytes,
            section,
            max_rows.min(self.remaining_rows),
            min_width,
            read,
        )?;
        self.remaining_rows -= rows.len();
        Ok(rows)
    }
}

fn decode_receipt(
    bytes: &[u8],
    key: DerivationKey,
    limit: usize,
) -> CodecResult<DerivationReceipt> {
    let mut r = ReceiptReader {
        bytes: Reader::new(bytes),
        remaining_rows: limit,
    };
    let findings = decode_findings(&mut r)?;
    let compose = decode_compose(&mut r, findings.as_slice().len())?;
    let admitted = r.rows("admit outcomes", compose.outcomes().len(), 5, |r| {
        let ordinal = r.u32_le()?;
        let disposition = match r.u8()? {
            0 => AdmissionDisposition::Admitted(key.assertion_id(ordinal)),
            1 => AdmissionDisposition::Dropped(read_admission_reason(r)?),
            tag => {
                return Err(AssertionSetCodecError::Tag {
                    section: "admit disposition",
                    tag,
                })
            }
        };
        Ok(AdmitReceiptRow {
            ordinal,
            disposition,
        })
    })?;
    let downgrades = r.rows("slot downgrades", MAX_SLOT_DOWNGRADES, 7, |r| {
        Ok(SlotDowngrade {
            ordinal: r.u32_le()?,
            role: SlotRole::new(r.u16_le()?),
            reason: read_downgrade_reason(r)?,
        })
    })?;
    let compose = compose.with_window_failures(r.window_failures()?)?;
    if !r.bytes.is_at_end() {
        return Err(AssertionSetCodecError::TrailingBytes("receipt"));
    }
    check_order("admit outcomes", &admitted, |row| row.ordinal)?;
    check_order("slot downgrades", &downgrades, |row| {
        (row.ordinal, row.role)
    })?;
    Ok(DerivationReceipt::new(
        StageState::Completed(findings),
        StageState::Completed(compose),
        StageState::Completed(AdmitRows::new(admitted, downgrades)?),
    )?)
}

fn decode_findings(reader: &mut ReceiptReader<'_>) -> CodecResult<DetectFindings> {
    let mut ids = (0..).map(SpanId);
    let findings = reader.rows("findings", MAX_DETECTED_SPANS, 14, |r| {
        Ok(DetectedSpan {
            id: ids.next().expect("bounded finding count"),
            label: DetectionLabelId(r.u16_le()?),
            span: Span::new(r.u32_le()?, r.u32_le()?)?,
            score: r.f32_le()?,
        })
    })?;
    Ok(DetectFindings::new(findings)?)
}

fn decode_compose(
    reader: &mut ReceiptReader<'_>,
    finding_count: usize,
) -> CodecResult<ComposeRows> {
    let used = reader.rows("used finding IDs", finding_count, 4, |r| {
        Ok(SpanId(r.u32_le()?))
    })?;
    let unused = reader.rows("unused finding IDs", finding_count - used.len(), 4, |r| {
        Ok(SpanId(r.u32_le()?))
    })?;
    let composed = reader.rows("compose outcomes", MAX_DERIVATION_CANDIDATES, 5, |r| {
        let ordinal = r.u32_le()?;
        let outcome = match r.u8()? {
            0 => ComposeDisposition::Decoded,
            1 => ComposeDisposition::Rejected(read_compose_reason(r)?),
            tag => {
                return Err(AssertionSetCodecError::Tag {
                    section: "compose disposition",
                    tag,
                })
            }
        };
        Ok(ComposeReceiptRow { ordinal, outcome })
    })?;
    check_order("used finding IDs", &used, |id| *id)?;
    check_order("unused finding IDs", &unused, |id| *id)?;
    check_order("compose outcomes", &composed, |row| row.ordinal)?;
    Ok(ComposeRows::new(used, unused, composed)?)
}

/// Encode a terminal stage receipt and its completed prerequisites.
pub fn encode_failed_derivation_receipt(
    receipt: &DerivationReceipt,
    limits: AssertionSetCodecLimits,
) -> CodecResult<Vec<u8>> {
    let limits = limits.capped();
    let mut out = Writer {
        bytes: Vec::new(),
        max: limits.max_bytes,
    };
    match (receipt.detect(), receipt.compose(), receipt.admit()) {
        (StageState::Failed(reason), StageState::NotRun, StageState::NotRun) => {
            out.put(&[0, detect_failure_tag(*reason)])?;
        }
        (StageState::Completed(findings), StageState::Failed(reason), StageState::NotRun) => {
            let failures = receipt.compose_window_failures();
            check_count(
                "receipt rows",
                findings.as_slice().len() + failures.len(),
                limits.max_receipt_rows,
            )?;
            out.put(&[1, compose_failure_tag(*reason)])?;
            encode_findings(findings.as_slice(), &mut out)?;
            encode_window_failures(failures, &mut out)?;
        }
        (
            StageState::Completed(findings),
            StageState::Completed(compose),
            StageState::Failed(reason),
        ) => {
            let count = findings.as_slice().len()
                + compose.used().len()
                + compose.unused().len()
                + compose.outcomes().len()
                + compose.window_failures().len();
            check_count("receipt rows", count, limits.max_receipt_rows)?;
            out.put(&[2, admit_failure_tag(*reason)])?;
            encode_findings(findings.as_slice(), &mut out)?;
            encode_compose(compose, &mut out)?;
            encode_window_failures(compose.window_failures(), &mut out)?;
        }
        _ => return Err(DerivationError::StageOrder.into()),
    }
    Ok(out.bytes)
}

pub fn decode_failed_derivation_receipt(
    bytes: &[u8],
    limits: AssertionSetCodecLimits,
) -> CodecResult<DerivationReceipt> {
    let limits = limits.capped();
    if bytes.len() > limits.max_bytes {
        return Err(AssertionSetCodecError::ByteLimit(limits.max_bytes));
    }
    let mut r = ReceiptReader {
        bytes: Reader::new(bytes),
        remaining_rows: limits.max_receipt_rows,
    };
    let receipt = match r.bytes.u8()? {
        0 => DerivationReceipt::new(
            StageState::Failed(read_detect_failure(&mut r.bytes)?),
            StageState::NotRun,
            StageState::NotRun,
        ),
        1 => {
            let reason = read_compose_failure(&mut r.bytes)?;
            let findings = decode_findings(&mut r)?;
            DerivationReceipt::new(
                StageState::Completed(findings),
                StageState::Failed(reason),
                StageState::NotRun,
            )?
            .with_failed_compose_windows(r.window_failures()?)
        }
        2 => {
            let reason = read_admit_failure(&mut r.bytes)?;
            let findings = decode_findings(&mut r)?;
            let compose = decode_compose(&mut r, findings.as_slice().len())?;
            let compose = compose.with_window_failures(r.window_failures()?)?;
            DerivationReceipt::new(
                StageState::Completed(findings),
                StageState::Completed(compose),
                StageState::Failed(reason),
            )
        }
        tag => {
            return Err(AssertionSetCodecError::Tag {
                section: "failed stage",
                tag,
            })
        }
    }?;
    if !r.bytes.is_at_end() {
        return Err(AssertionSetCodecError::TrailingBytes("failure receipt"));
    }
    Ok(receipt)
}

macro_rules! reason_tags {
    ($encode:ident, $decode:ident, $reason:ident, $section:literal;
     $( $tag:literal => $variant:ident ),+ $(,)?) => {
        fn $encode(reason: $reason) -> u8 {
            match reason {
                $( $reason::$variant => $tag, )+
            }
        }

        fn $decode(r: &mut Reader<'_>) -> CodecResult<$reason> {
            match r.u8()? {
                $( $tag => Ok($reason::$variant), )+
                tag => Err(AssertionSetCodecError::Tag { section: $section, tag }),
            }
        }
    };
}

reason_tags!(detect_failure_tag, read_detect_failure, DetectFailure, "detect failure";
    0 => Deferred, 1 => Deadline, 2 => Provider, 3 => InvalidOutput, 4 => LimitExceeded,
);
reason_tags!(compose_failure_tag, read_compose_failure, ComposeFailure, "compose failure";
    0 => Deferred, 1 => Deadline, 2 => Provider, 3 => InvalidOutput, 4 => LimitExceeded,
);
reason_tags!(admit_failure_tag, read_admit_failure, AdmitFailure, "admit failure";
    0 => Deferred, 1 => Deadline, 2 => StaleAttempt, 3 => OwnerRefused,
);

fn write_compose_reason(out: &mut Writer, reason: ComposeReason) -> CodecResult<()> {
    let tag = match reason {
        ComposeReason::MalformedCandidate => 0,
        ComposeReason::MalformedCitation => 1,
        ComposeReason::MalformedTime => 2,
        ComposeReason::MalformedQuantity => 3,
        ComposeReason::LimitExceeded => 4,
        ComposeReason::MalformedTimeAt(path) => {
            out.byte(5)?;
            return out.put(&path.to_bytes());
        }
    };
    out.byte(tag)
}

fn read_compose_reason(r: &mut Reader<'_>) -> CodecResult<ComposeReason> {
    let reason = match r.u8()? {
        0 => ComposeReason::MalformedCandidate,
        1 => ComposeReason::MalformedCitation,
        2 => ComposeReason::MalformedTime,
        3 => ComposeReason::MalformedQuantity,
        4 => ComposeReason::LimitExceeded,
        5 => {
            let row = r.u8()?;
            let field = r.u8()?;
            let path =
                TimeRejectionPath::from_bytes([row, field]).ok_or(AssertionSetCodecError::Tag {
                    section: "malformed time field path",
                    tag: field,
                })?;
            ComposeReason::MalformedTimeAt(path)
        }
        tag => {
            return Err(AssertionSetCodecError::Tag {
                section: "compose reason",
                tag,
            })
        }
    };
    Ok(reason)
}

reason_tags!(downgrade_tag, read_downgrade_reason, DowngradeReason, "downgrade reason";
    0 => MissingEntityEvidence,
    1 => IncompatibleEntityEvidence,
    2 => UnresolvedEntity,
);

fn admission_tag(reason: AdmissionReason) -> u8 {
    match reason {
        AdmissionReason::ComposeRejected(_) => 0,
        AdmissionReason::InvalidCitation => 1,
        AdmissionReason::InvalidReference => 2,
        AdmissionReason::CyclicReference => 3,
        AdmissionReason::InvalidRoleShape => 4,
        AdmissionReason::IncompatibleValue => 5,
        AdmissionReason::InvalidAssertion => 6,
    }
}

fn read_admission_reason(r: &mut Reader<'_>) -> CodecResult<AdmissionReason> {
    match r.u8()? {
        0 => Ok(AdmissionReason::ComposeRejected(read_compose_reason(r)?)),
        1 => Ok(AdmissionReason::InvalidCitation),
        2 => Ok(AdmissionReason::InvalidReference),
        3 => Ok(AdmissionReason::CyclicReference),
        4 => Ok(AdmissionReason::InvalidRoleShape),
        5 => Ok(AdmissionReason::IncompatibleValue),
        6 => Ok(AdmissionReason::InvalidAssertion),
        tag => Err(AssertionSetCodecError::Tag {
            section: "admit reason",
            tag,
        }),
    }
}

mod row {
    use serde::de::{self, DeserializeSeed, EnumAccess, SeqAccess, VariantAccess, Visitor};
    use serde::ser::{
        self, Impossible, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    };
    use serde::{Deserialize, Serialize};

    use super::{Assertion, AssertionSetCodecError as Error, CodecResult, Reader, Writer};

    impl ser::Error for Error {
        fn custom<T: std::fmt::Display>(msg: T) -> Self {
            Self::Row(msg.to_string())
        }
    }

    impl de::Error for Error {
        fn custom<T: std::fmt::Display>(msg: T) -> Self {
            Self::Row(msg.to_string())
        }
    }

    pub fn encode(row: &Assertion, out: &mut Writer) -> CodecResult<()> {
        row.serialize(Encoder(out))
    }

    pub fn decode(bytes: &[u8]) -> CodecResult<Assertion> {
        let mut input = Reader::new(bytes);
        let row = Assertion::deserialize(Decoder(&mut input))?;
        if !input.is_at_end() {
            return Err(Error::TrailingBytes("row"));
        }
        Ok(row)
    }

    fn unsupported() -> Error {
        Error::Row("unsupported field shape".into())
    }

    struct Encoder<'a>(&'a mut Writer);

    impl Encoder<'_> {
        fn variant(&mut self, index: u32) -> CodecResult<()> {
            self.0.byte(u8::try_from(index).map_err(|_| unsupported())?)
        }
    }

    macro_rules! write_scalars {
        ($( $method:ident : $ty:ty => $bytes:ident ),+ $(,)?) => {
            $(
                fn $method(self, value: $ty) -> CodecResult<()> {
                    self.0.put(&value.$bytes())
                }
            )+
        };
    }

    // Row fields are positional. Sequence lengths are u32, tags are u8, and UUIDs and
    // memory IDs retain their byte order. All other scalars are little-endian.
    impl ser::Serializer for Encoder<'_> {
        type Ok = ();
        type Error = Error;
        type SerializeSeq = Self;
        type SerializeTuple = Self;
        type SerializeTupleStruct = Impossible<(), Error>;
        type SerializeTupleVariant = Impossible<(), Error>;
        type SerializeMap = Impossible<(), Error>;
        type SerializeStruct = Self;
        type SerializeStructVariant = Self;

        write_scalars!(
            serialize_i8: i8 => to_le_bytes,
            serialize_i16: i16 => to_le_bytes,
            serialize_i32: i32 => to_le_bytes,
            serialize_i64: i64 => to_le_bytes,
            serialize_i128: i128 => to_le_bytes,
            serialize_u8: u8 => to_le_bytes,
            serialize_u16: u16 => to_le_bytes,
            serialize_u32: u32 => to_le_bytes,
            serialize_u64: u64 => to_le_bytes,
            serialize_u128: u128 => to_be_bytes,
            serialize_f32: f32 => to_le_bytes,
            serialize_f64: f64 => to_le_bytes,
        );

        fn is_human_readable(&self) -> bool {
            false
        }

        fn serialize_bool(self, value: bool) -> CodecResult<()> {
            self.0.byte(u8::from(value))
        }

        fn serialize_none(self) -> CodecResult<()> {
            self.0.byte(0)
        }

        fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> CodecResult<()> {
            self.0.byte(1)?;
            value.serialize(self)
        }

        fn serialize_unit_variant(
            mut self,
            _: &'static str,
            index: u32,
            _: &'static str,
        ) -> CodecResult<()> {
            self.variant(index)
        }

        fn serialize_newtype_struct<T: Serialize + ?Sized>(
            self,
            _: &'static str,
            value: &T,
        ) -> CodecResult<()> {
            value.serialize(self)
        }

        fn serialize_newtype_variant<T: Serialize + ?Sized>(
            mut self,
            _: &'static str,
            index: u32,
            _: &'static str,
            value: &T,
        ) -> CodecResult<()> {
            self.variant(index)?;
            value.serialize(self)
        }

        fn serialize_seq(self, len: Option<usize>) -> CodecResult<Self> {
            self.0.count(len.ok_or_else(unsupported)?)?;
            Ok(self)
        }

        fn serialize_tuple(self, _: usize) -> CodecResult<Self> {
            Ok(self)
        }

        fn serialize_struct(self, _: &'static str, _: usize) -> CodecResult<Self> {
            Ok(self)
        }

        fn serialize_struct_variant(
            mut self,
            _: &'static str,
            index: u32,
            _: &'static str,
            _: usize,
        ) -> CodecResult<Self> {
            self.variant(index)?;
            Ok(self)
        }

        fn serialize_bytes(self, value: &[u8]) -> CodecResult<()> {
            if value.len() != 16 {
                return Err(unsupported());
            }
            self.0.put(value)
        }

        fn serialize_unit(self) -> CodecResult<()> {
            Ok(())
        }

        fn serialize_str(self, value: &str) -> CodecResult<()> {
            self.0.count(value.len())?;
            self.0.put(value.as_bytes())
        }

        fn serialize_char(self, _: char) -> CodecResult<()> {
            Err(unsupported())
        }

        fn serialize_unit_struct(self, _: &'static str) -> CodecResult<()> {
            Err(unsupported())
        }

        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> CodecResult<Self::SerializeTupleStruct> {
            Err(unsupported())
        }

        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> CodecResult<Self::SerializeTupleVariant> {
            Err(unsupported())
        }

        fn serialize_map(self, _: Option<usize>) -> CodecResult<Self::SerializeMap> {
            Err(unsupported())
        }
    }

    macro_rules! encode_members {
        ($kind:ident, $method:ident $(, $key:ident)?) => {
            impl $kind for Encoder<'_> {
                type Ok = ();
                type Error = Error;

                fn $method<T: Serialize + ?Sized>(
                    &mut self, $( $key: &'static str, )? value: &T,
                ) -> CodecResult<()> {
                    value.serialize(Encoder(self.0))
                }

                fn end(self) -> CodecResult<()> {
                    Ok(())
                }
            }
        };
    }

    encode_members!(SerializeSeq, serialize_element);
    encode_members!(SerializeTuple, serialize_element);
    encode_members!(SerializeStruct, serialize_field, _key);
    encode_members!(SerializeStructVariant, serialize_field, _key);

    struct Decoder<'a, 'de>(&'a mut Reader<'de>);

    macro_rules! read_scalars {
        ($( $method:ident => $visit:ident : $ty:ty, $bytes:ident ),+ $(,)?) => {
            $(
                fn $method<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
                    let bytes = self.0.take(std::mem::size_of::<$ty>())?;
                    let value = <$ty>::$bytes(bytes.try_into().expect("scalar width checked"));
                    visitor.$visit(value)
                }
            )+
        };
    }

    impl<'de> de::Deserializer<'de> for Decoder<'_, 'de> {
        type Error = Error;

        read_scalars!(
            deserialize_i8 => visit_i8: i8, from_le_bytes,
            deserialize_i16 => visit_i16: i16, from_le_bytes,
            deserialize_i32 => visit_i32: i32, from_le_bytes,
            deserialize_i64 => visit_i64: i64, from_le_bytes,
            deserialize_i128 => visit_i128: i128, from_le_bytes,
            deserialize_u8 => visit_u8: u8, from_le_bytes,
            deserialize_u16 => visit_u16: u16, from_le_bytes,
            deserialize_u32 => visit_u32: u32, from_le_bytes,
            deserialize_u64 => visit_u64: u64, from_le_bytes,
            deserialize_u128 => visit_u128: u128, from_be_bytes,
            deserialize_f32 => visit_f32: f32, from_le_bytes,
            deserialize_f64 => visit_f64: f64, from_le_bytes,
        );

        fn is_human_readable(&self) -> bool {
            false
        }

        fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
            match self.0.u8()? {
                0 => visitor.visit_bool(false),
                1 => visitor.visit_bool(true),
                tag => Err(Error::Tag {
                    section: "row boolean",
                    tag,
                }),
            }
        }

        fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
            match self.0.u8()? {
                0 => visitor.visit_none(),
                1 => visitor.visit_some(self),
                tag => Err(Error::Tag {
                    section: "row option",
                    tag,
                }),
            }
        }

        fn deserialize_newtype_struct<V: Visitor<'de>>(
            self,
            _: &'static str,
            visitor: V,
        ) -> CodecResult<V::Value> {
            visitor.visit_newtype_struct(self)
        }

        fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
            let count = self.0.u32_le()? as usize;
            super::check_count("row members", count, self.0.remaining())?;
            self.deserialize_tuple(count, visitor)
        }

        fn deserialize_tuple<V: Visitor<'de>>(
            self,
            len: usize,
            visitor: V,
        ) -> CodecResult<V::Value> {
            let mut seq = Members {
                reader: self.0,
                remaining: len,
            };
            let value = visitor.visit_seq(&mut seq)?;
            if seq.remaining != 0 {
                return Err(Error::Row("unconsumed row members".into()));
            }
            Ok(value)
        }

        fn deserialize_struct<V: Visitor<'de>>(
            self,
            _: &'static str,
            fields: &'static [&'static str],
            visitor: V,
        ) -> CodecResult<V::Value> {
            self.deserialize_tuple(fields.len(), visitor)
        }

        fn deserialize_enum<V: Visitor<'de>>(
            self,
            _: &'static str,
            variants: &'static [&'static str],
            visitor: V,
        ) -> CodecResult<V::Value> {
            let tag = self.0.u8()?;
            if usize::from(tag) >= variants.len() {
                return Err(Error::Tag {
                    section: "row variant",
                    tag,
                });
            }
            visitor.visit_enum(Tagged { tag, decoder: self })
        }

        fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
            visitor.visit_borrowed_bytes(self.0.take(16)?)
        }

        fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
            let len = self.0.u32_le()? as usize;
            let text = std::str::from_utf8(self.0.take(len)?)
                .map_err(|err| Error::Row(err.to_string()))?;
            visitor.visit_borrowed_str(text)
        }

        fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
            self.deserialize_str(visitor)
        }

        fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> CodecResult<V::Value> {
            visitor.visit_unit()
        }

        fn deserialize_any<V: Visitor<'de>>(self, _: V) -> CodecResult<V::Value> {
            Err(unsupported())
        }

        serde::forward_to_deserialize_any! {
            char byte_buf unit_struct tuple_struct map identifier ignored_any
        }
    }

    struct Members<'a, 'de> {
        reader: &'a mut Reader<'de>,
        remaining: usize,
    }

    impl<'de> SeqAccess<'de> for Members<'_, 'de> {
        type Error = Error;

        fn size_hint(&self) -> Option<usize> {
            Some(self.remaining)
        }

        fn next_element_seed<T: DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> CodecResult<Option<T::Value>> {
            if self.remaining == 0 {
                return Ok(None);
            }
            self.remaining -= 1;
            seed.deserialize(Decoder(self.reader)).map(Some)
        }
    }

    struct Tagged<'a, 'de> {
        tag: u8,
        decoder: Decoder<'a, 'de>,
    }

    impl<'a, 'de> EnumAccess<'de> for Tagged<'a, 'de> {
        type Error = Error;
        type Variant = Decoder<'a, 'de>;

        fn variant_seed<T: DeserializeSeed<'de>>(
            self,
            seed: T,
        ) -> CodecResult<(T::Value, Self::Variant)> {
            let tag = seed.deserialize(de::value::U32Deserializer::<Error>::new(u32::from(
                self.tag,
            )))?;
            Ok((tag, self.decoder))
        }
    }

    impl<'de> VariantAccess<'de> for Decoder<'_, 'de> {
        type Error = Error;

        fn unit_variant(self) -> CodecResult<()> {
            Ok(())
        }

        fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> CodecResult<T::Value> {
            seed.deserialize(self)
        }

        fn tuple_variant<V: Visitor<'de>>(self, _: usize, _: V) -> CodecResult<V::Value> {
            Err(unsupported())
        }

        fn struct_variant<V: Visitor<'de>>(
            self,
            fields: &'static [&'static str],
            visitor: V,
        ) -> CodecResult<V::Value> {
            de::Deserializer::deserialize_tuple(self, fields.len(), visitor)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_time_rejection_path_roundtrips_and_rejects_invalid_codes() {
        let path = TimeRejectionPath::for_proposal(2, "relative.span.duration.amount");
        let reason = ComposeReason::MalformedTimeAt(path);
        let mut out = Writer {
            bytes: Vec::new(),
            max: 3,
        };
        write_compose_reason(&mut out, reason).unwrap();
        assert_eq!(
            read_compose_reason(&mut Reader::new(&out.bytes)).unwrap(),
            reason
        );
        assert!(read_compose_reason(&mut Reader::new(&[5, 4, 0])).is_err());
        assert!(read_compose_reason(&mut Reader::new(&[5, 1, u8::MAX])).is_err());
        assert!(read_compose_reason(&mut Reader::new(&out.bytes[..2])).is_err());
    }
}
