use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason,
    AdmitFailure, AdmitReceiptRow, AdmitRows, AssertionId, AssertionSetRows, ComposeDisposition,
    ComposeFailure, ComposeReason, ComposeReceiptRow, ComposeRefusal, ComposeRows,
    ComposeWindowFailure, DerivationError, DerivationGeneration, DerivationKey, DerivationReceipt,
    DesignationFailure, DetectFailure, DetectFindings, DetectReceipt, DetectedSpan,
    DetectionLabelId, DowngradeReason, FactFieldPath, LinkFailure, OpenedRole, PlacementFailure,
    ReferentKeyKind, RefusalDetail, RefusedFact, RefusedLink, RefusedRole, RefusedWords,
    RoleOpening, SchemaGenerationId, SlotDowngrade, SpanId, StageState, MAX_COMPOSE_WINDOWS,
    MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS, MAX_RECEIPT_LISTED_ROWS, MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::{
    Assertion, AssertionError, AssertionTimeError, ReferenceLabel, SourceContextError,
    StructuralSlot, Value, ValueError,
};
use brain_core::time::{Span, SpanError};

use super::{is_tenant_memory, Reader, WalPayloadError, MAX_DERIVATION_RECORD_BYTES};

const ASSERTION_SET_FORMAT: &[u8] = b"canonical-assertion-set\0";

const MAX_RECEIPT_ROWS: usize = 2 * MAX_DETECTED_SPANS
    + 2 * MAX_DERIVATION_CANDIDATES
    + MAX_SLOT_DOWNGRADES
    + 2 * MAX_RECEIPT_LISTED_ROWS
    + MAX_COMPOSE_WINDOWS
    + 1;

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
    #[error("invalid compose fact field path")]
    FactPath,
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
    #[error("invalid source span: {0}")]
    Span(#[from] SpanError),
    #[error("invalid assertion set domain data: {0}")]
    Domain(#[from] DerivationError),
    #[error("assertion {ordinal} references invalid assertion {target:?}")]
    Reference { ordinal: u32, target: AssertionId },
    #[error("invalid assertion row: {0}")]
    Row(#[from] AssertionError),
    #[error("invalid assertion value: {0}")]
    Value(#[from] ValueError),
    #[error("invalid assertion time: {0}")]
    Time(#[from] AssertionTimeError),
    #[error("invalid assertion source time: {0}")]
    CreatedAt(#[from] SourceContextError),
    #[error("invalid temporal value: {0}")]
    Temporal(#[from] brain_core::time::TimeError),
    #[error("assertion field is not valid UTF-8: {0}")]
    Text(#[from] std::str::Utf8Error),
    #[error("invalid {0} in assertion row")]
    InvalidField(&'static str),
    #[error("refused fact words are blank, too long or not UTF-8")]
    RefusedFact,
    #[error("refusal detail words are blank, untrimmed, too long or not UTF-8")]
    RefusalWords,
    #[error("refusal detail disagrees with its reason")]
    RefusalDetail,
    #[error("opened role has a referent key but no words")]
    OpenedKeyWords,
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
    check_references(key, assertions)?;
    let receipt = ReceiptRows::new(rows.receipt(), limits.max_receipt_rows)?;

    let mut out = Writer {
        bytes: Vec::new(),
        max: limits.max_bytes,
    };
    out.put(ASSERTION_SET_FORMAT)?;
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

/// Decode rows against the utterance for the recorded source revision.
pub fn decode_assertion_set_rows(
    bytes: &[u8],
    limits: AssertionSetCodecLimits,
    memory_text: &str,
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
        row::decode(read_section(r)?, memory_text)
    })?;
    check_order("assertions", &assertions, Assertion::id)?;
    check_references(key, &assertions)?;
    let receipt = decode_receipt(read_section(&mut r)?, key, limits.max_receipt_rows)?;
    if let StageState::Completed(findings) = receipt.detect() {
        for finding in findings.as_slice() {
            finding.span.slice(memory_text)?;
        }
    }
    for failure in receipt.compose_window_failures() {
        failure.span.slice(memory_text)?;
    }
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

fn check_references(key: DerivationKey, assertions: &[Assertion]) -> CodecResult<()> {
    for assertion in assertions {
        let fillers = assertion
            .roles()
            .iter()
            .map(|role| role.filler())
            .chain(assertion.circumstances().iter().map(|row| row.filler()));
        let targets = fillers.filter_map(|filler| match &filler.value {
            Value::Assertion(target) => Some(*target),
            Value::Time(time) => time.anchor().map(|anchor| anchor.target()),
            Value::Quantity(quantity) => quantity.subset_of().map(|reference| reference.assertion),
            _ => None,
        });
        for target in targets.chain(assertion.links().iter().map(|link| link.target)) {
            if target.key() != key
                || target.ordinal() == assertion.id()
                || assertions
                    .binary_search_by_key(&target.ordinal(), Assertion::id)
                    .is_err()
            {
                return Err(AssertionSetCodecError::Reference {
                    ordinal: assertion.id(),
                    target,
                });
            }
        }
    }
    Ok(())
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
    detect: &'a DetectReceipt,
    compose: &'a ComposeRows,
    admit: &'a AdmitRows,
}

impl<'a> ReceiptRows<'a> {
    fn new(receipt: &'a DerivationReceipt, limit: usize) -> CodecResult<Self> {
        let (StageState::Completed(compose), StageState::Completed(admit)) =
            (receipt.compose(), receipt.admit())
        else {
            return Err(DerivationError::IncompleteReceipt.into());
        };
        let detect = receipt.detect();
        let count = finding_count(detect)
            + compose.used().len()
            + compose.unused().len()
            + compose.outcomes().len()
            + compose.window_failures().len()
            + compose.opened().len()
            + admit.outcomes().len()
            + admit.downgrades().len()
            + admit.diagnostics().len();
        check_count("receipt rows", count, limit)?;
        Ok(Self {
            detect,
            compose,
            admit,
        })
    }

    fn encode(&self, out: &mut Writer) -> CodecResult<()> {
        encode_detection(self.detect, out)?;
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
            out.byte(slot_tag(row.slot))?;
            out.put(&row.filler.to_le_bytes())?;
            out.byte(downgrade_tag(row.reason))?;
        }
        out.put(&self.admit.diagnostics().total().to_le_bytes())?;
        out.count(self.admit.diagnostics().len())?;
        for row in self.admit.diagnostics() {
            out.put(&row.ordinal.to_le_bytes())?;
            out.byte(diagnostic_tag(row.kind))?;
            match row.path {
                Some(path) => write_fact_path(out, path)?,
                None => out.byte(0)?,
            }
        }
        encode_window_failures(self.compose.window_failures(), out)
    }
}

fn finding_count(detect: &DetectReceipt) -> usize {
    match detect {
        StageState::Completed(findings) => findings.as_slice().len(),
        _ => 0,
    }
}

fn encode_detection(detect: &DetectReceipt, out: &mut Writer) -> CodecResult<()> {
    match detect {
        StageState::NotRun => out.byte(0),
        StageState::Failed(reason) => out.put(&[1, detect_failure_tag(*reason)]),
        StageState::Completed(findings) => {
            out.byte(2)?;
            encode_findings(findings.as_slice(), out)
        }
    }
}

fn decode_detection(reader: &mut ReceiptReader<'_>) -> CodecResult<DetectReceipt> {
    match reader.bytes.u8()? {
        0 => Ok(StageState::NotRun),
        1 => Ok(StageState::Failed(read_detect_failure(&mut reader.bytes)?)),
        2 => decode_findings(reader).map(StageState::Completed),
        tag => Err(AssertionSetCodecError::Tag {
            section: "detection disposition",
            tag,
        }),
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
        match &row.outcome {
            ComposeDisposition::Decoded => out.byte(0)?,
            ComposeDisposition::Refused(refusal) => {
                if !refusal.is_recorded() {
                    return Err(AssertionSetCodecError::RefusalDetail);
                }
                out.byte(1)?;
                write_compose_reason(out, refusal.reason())?;
                write_fact_path(out, refusal.path())?;
                write_refused_fact(out, refusal.fact())?;
                write_refusal_detail(out, refusal.detail())?;
            }
            ComposeDisposition::Rejected(_) => return Err(AssertionSetCodecError::FactPath),
        }
    }
    out.put(&compose.opened().total().to_le_bytes())?;
    out.count(compose.opened().len())?;
    for role in compose.opened() {
        write_opened_role(out, role)?;
    }
    Ok(())
}

/// One referring role a decoded fact kept open: the compose ordinal (u32
/// LE), the role's fact path, slot tag, reference label tag, key tag (0 kept
/// as its words, 1 name, 2 description), its words (a length byte, 0 when
/// absent, then UTF-8) and the placement failure tag. A key always carries
/// its words.
fn write_opened_role(out: &mut Writer, role: &OpenedRole) -> CodecResult<()> {
    let opening = &role.opening;
    if opening.key().is_some() && opening.words().is_none() {
        return Err(AssertionSetCodecError::OpenedKeyWords);
    }
    out.put(&role.ordinal.to_le_bytes())?;
    write_fact_path(out, opening.path())?;
    out.byte(slot_tag(opening.slot()))?;
    out.byte(reference_label_tag(opening.label()))?;
    out.byte(referent_key_tag(opening.key()))?;
    write_detail_words(out, opening.words())?;
    out.byte(placement_failure_tag(opening.cause()))
}

fn read_opened_role(r: &mut Reader<'_>) -> CodecResult<OpenedRole> {
    let ordinal = r.u32_le()?;
    let path = read_fact_path(r)?.ok_or(AssertionSetCodecError::FactPath)?;
    let slot = read_slot(r)?;
    let label = read_reference_label(r)?;
    let key = read_referent_key(r)?;
    let words = read_detail_words(r)?;
    let cause = read_placement_failure(r)?;
    if key.is_some() && words.is_none() {
        return Err(AssertionSetCodecError::OpenedKeyWords);
    }
    Ok(OpenedRole {
        ordinal,
        opening: RoleOpening::new(path, slot, label, key, words, cause),
    })
}

fn referent_key_tag(key: Option<ReferentKeyKind>) -> u8 {
    match key {
        None => 0,
        Some(ReferentKeyKind::Name) => 1,
        Some(ReferentKeyKind::Description) => 2,
    }
}

fn read_referent_key(r: &mut Reader<'_>) -> CodecResult<Option<ReferentKeyKind>> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(ReferentKeyKind::Name)),
        2 => Ok(Some(ReferentKeyKind::Description)),
        tag => Err(AssertionSetCodecError::Tag {
            section: "referent key",
            tag,
        }),
    }
}

fn write_fact_path(out: &mut Writer, path: FactFieldPath) -> CodecResult<()> {
    let rendered = path.to_string();
    out.byte(u8::try_from(rendered.len()).expect("bounded fact path"))?;
    out.put(rendered.as_bytes())
}

/// A refusal's withheld fact: tag 0 when it records none, else tag 1, then
/// the relation and the subject words, each a length byte and UTF-8.
fn write_refused_fact(out: &mut Writer, fact: Option<&RefusedFact>) -> CodecResult<()> {
    let Some(fact) = fact else {
        return out.byte(0);
    };
    out.byte(1)?;
    for words in [fact.relation(), fact.subject()] {
        out.byte(u8::try_from(words.len()).map_err(|_| AssertionSetCodecError::RefusedFact)?)?;
        out.put(words.as_bytes())?;
    }
    Ok(())
}

fn read_refused_fact(reader: &mut Reader<'_>) -> CodecResult<Option<RefusedFact>> {
    match reader.u8()? {
        0 => Ok(None),
        1 => {
            let relation = read_refused_words(reader)?;
            let subject = read_refused_words(reader)?;
            RefusedFact::new(relation, subject)
                .filter(|fact| fact.relation() == relation && fact.subject() == subject)
                .map(Some)
                .ok_or(AssertionSetCodecError::RefusedFact)
        }
        tag => Err(AssertionSetCodecError::Tag {
            section: "refused fact",
            tag,
        }),
    }
}

/// A refusal's detail: tag 0 when it records none; tag 1 for a refused
/// role, then its relation, slot tag, reference label tag, words and
/// designation failure tag; tag 2 for a refused link, then its relation and
/// link failure tag. Optional words are a length byte, 0 when absent, then
/// UTF-8.
fn write_refusal_detail(out: &mut Writer, detail: Option<&RefusalDetail>) -> CodecResult<()> {
    match detail {
        None => out.byte(0),
        Some(RefusalDetail::Role(role)) => {
            out.byte(1)?;
            write_detail_words(out, role.relation())?;
            out.byte(slot_tag(role.slot()))?;
            out.byte(reference_label_tag(role.label()))?;
            write_detail_words(out, role.words())?;
            out.byte(designation_failure_tag(role.cause()))
        }
        Some(RefusalDetail::Link(link)) => {
            out.byte(2)?;
            write_detail_words(out, link.relation())?;
            out.byte(link_failure_tag(link.cause()))
        }
    }
}

fn write_detail_words(out: &mut Writer, words: Option<&RefusedWords>) -> CodecResult<()> {
    let words = words.map_or("", RefusedWords::as_str);
    out.byte(u8::try_from(words.len()).map_err(|_| AssertionSetCodecError::RefusalWords)?)?;
    out.put(words.as_bytes())
}

fn read_refusal_detail(reader: &mut Reader<'_>) -> CodecResult<Option<RefusalDetail>> {
    match reader.u8()? {
        0 => Ok(None),
        1 => {
            let relation = read_detail_words(reader)?;
            let slot = read_slot(reader)?;
            let label = read_reference_label(reader)?;
            let words = read_detail_words(reader)?;
            let cause = read_designation_failure(reader)?;
            Ok(Some(RefusalDetail::Role(RefusedRole::new(
                relation, slot, label, words, cause,
            ))))
        }
        2 => {
            let relation = read_detail_words(reader)?;
            let cause = read_link_failure(reader)?;
            Ok(Some(RefusalDetail::Link(RefusedLink::new(relation, cause))))
        }
        tag => Err(AssertionSetCodecError::Tag {
            section: "refusal detail",
            tag,
        }),
    }
}

fn read_detail_words(reader: &mut Reader<'_>) -> CodecResult<Option<RefusedWords>> {
    let length = reader.u8()? as usize;
    if length == 0 {
        return Ok(None);
    }
    let words = std::str::from_utf8(reader.take(length)?)
        .map_err(|_| AssertionSetCodecError::RefusalWords)?;
    RefusedWords::exact(words)
        .map(Some)
        .ok_or(AssertionSetCodecError::RefusalWords)
}

fn read_refused_words<'a>(reader: &mut Reader<'a>) -> CodecResult<&'a str> {
    let length = reader.u8()? as usize;
    std::str::from_utf8(reader.take(length)?).map_err(|_| AssertionSetCodecError::RefusedFact)
}

fn read_fact_path(reader: &mut Reader<'_>) -> CodecResult<Option<FactFieldPath>> {
    let length = reader.u8()? as usize;
    if length == 0 {
        return Ok(None);
    }
    let text =
        std::str::from_utf8(reader.take(length)?).map_err(|_| AssertionSetCodecError::FactPath)?;
    text.parse()
        .map(Some)
        .map_err(|_| AssertionSetCodecError::FactPath)
}

fn encode_window_failures(failures: &[ComposeWindowFailure], out: &mut Writer) -> CodecResult<()> {
    out.count(failures.len())?;
    for failure in failures {
        out.put(&failure.window.to_le_bytes())?;
        out.put(&failure.span.start().to_le_bytes())?;
        out.put(&failure.span.end().to_le_bytes())?;
        out.byte(compose_failure_tag(failure.reason))?;
    }
    Ok(())
}

struct ReceiptReader<'a> {
    bytes: Reader<'a>,
    remaining_rows: usize,
}

impl ReceiptReader<'_> {
    fn window_failures(&mut self) -> CodecResult<Box<[ComposeWindowFailure]>> {
        let failures = self.rows(
            "compose window failures",
            MAX_COMPOSE_WINDOWS + 1,
            13,
            |r| {
                Ok(ComposeWindowFailure {
                    window: r.u32_le()?,
                    span: Span::new(r.u32_le()?, r.u32_le()?)?,
                    reason: read_compose_failure(r)?,
                })
            },
        )?;
        Ok(failures.into_boxed_slice())
    }

    /// The stored total of a listed collection, read before its rows.
    fn listed_total(&mut self) -> CodecResult<u32> {
        Ok(self.bytes.u32_le()?)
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
    let detect = decode_detection(&mut r)?;
    let compose = decode_compose(&mut r, finding_count(&detect))?;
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
    let downgrades = r.rows("slot downgrades", MAX_SLOT_DOWNGRADES, 8, |r| {
        Ok(SlotDowngrade {
            ordinal: r.u32_le()?,
            slot: read_slot(r)?,
            filler: r.u16_le()?,
            reason: read_downgrade_reason(r)?,
        })
    })?;
    let diagnostics_total = r.listed_total()?;
    let diagnostics = r.rows("admission diagnostics", MAX_RECEIPT_LISTED_ROWS, 6, |r| {
        Ok(AdmissionDiagnostic {
            ordinal: r.u32_le()?,
            kind: read_diagnostic(r)?,
            path: read_fact_path(r)?,
        })
    })?;
    let compose = compose.with_window_failures(r.window_failures()?)?;
    if !r.bytes.is_at_end() {
        return Err(AssertionSetCodecError::TrailingBytes("receipt"));
    }
    check_order("admit outcomes", &admitted, |row| row.ordinal)?;
    check_order("slot downgrades", &downgrades, |row| {
        (row.ordinal, row.filler)
    })?;
    let diagnostic_key = |row: &AdmissionDiagnostic| (row.ordinal, row.kind, row.path);
    if diagnostics
        .windows(2)
        .any(|pair| diagnostic_key(&pair[0]) > diagnostic_key(&pair[1]))
    {
        return Err(AssertionSetCodecError::Order("admission diagnostics"));
    }
    Ok(DerivationReceipt::new(
        detect,
        StageState::Completed(compose),
        StageState::Completed(AdmitRows::stored(
            admitted,
            downgrades,
            diagnostics,
            diagnostics_total,
        )?),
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
            1 => {
                let reason = read_compose_reason(r)?;
                let path = read_fact_path(r)?.ok_or(AssertionSetCodecError::FactPath)?;
                let fact = read_refused_fact(r)?;
                let refusal = match read_refusal_detail(r)? {
                    Some(detail) if reason == ComposeReason::InvalidReference => {
                        ComposeRefusal::unresolved(path, detail)
                    }
                    Some(_) => return Err(AssertionSetCodecError::RefusalDetail),
                    None => ComposeRefusal::new(reason, path),
                };
                if !refusal.is_recorded() {
                    return Err(AssertionSetCodecError::RefusalDetail);
                }
                ComposeDisposition::Refused(match fact {
                    Some(fact) => refusal.withholding(fact),
                    None => refusal,
                })
            }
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
    let opened_total = reader.listed_total()?;
    let opened = reader.rows(
        "opened roles",
        MAX_RECEIPT_LISTED_ROWS,
        10,
        read_opened_role,
    )?;
    check_order("opened roles", &opened, |role| {
        (role.ordinal, role.opening.path())
    })?;
    Ok(ComposeRows::new(used, unused, composed)?.with_stored_opened(opened, opened_total)?)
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
        (detect, StageState::Failed(reason), StageState::NotRun) => {
            let failures = receipt.compose_window_failures();
            check_count(
                "receipt rows",
                finding_count(detect) + failures.len(),
                limits.max_receipt_rows,
            )?;
            out.put(&[1, compose_failure_tag(*reason)])?;
            encode_detection(detect, &mut out)?;
            encode_window_failures(failures, &mut out)?;
        }
        (detect, StageState::Completed(compose), StageState::Failed(reason)) => {
            let count = finding_count(detect)
                + compose.used().len()
                + compose.unused().len()
                + compose.outcomes().len()
                + compose.window_failures().len()
                + compose.opened().len();
            check_count("receipt rows", count, limits.max_receipt_rows)?;
            out.put(&[2, admit_failure_tag(*reason)])?;
            encode_detection(detect, &mut out)?;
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
            let detect = decode_detection(&mut r)?;
            DerivationReceipt::new(detect, StageState::Failed(reason), StageState::NotRun)?
                .with_failed_compose_windows(r.window_failures()?)
        }
        2 => {
            let reason = read_admit_failure(&mut r.bytes)?;
            let detect = decode_detection(&mut r)?;
            let compose = decode_compose(&mut r, finding_count(&detect))?;
            let compose = compose.with_window_failures(r.window_failures()?)?;
            DerivationReceipt::new(
                detect,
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
    0 => Deferred, 1 => Deadline, 2 => Unavailable, 3 => InvalidOutput, 4 => LimitExceeded,
);
reason_tags!(compose_failure_tag, read_compose_failure, ComposeFailure, "compose failure";
    0 => Deferred, 1 => Deadline, 2 => ProviderRefused, 3 => InvalidOutput, 4 => LimitExceeded,
    5 => Unavailable, 6 => Declined,
);
reason_tags!(admit_failure_tag, read_admit_failure, AdmitFailure, "admit failure";
    0 => Deferred, 1 => Deadline, 2 => StaleAttempt, 3 => OwnerRefused,
);
reason_tags!(slot_tag, read_slot, StructuralSlot, "structural slot";
    0 => Subject, 1 => Object, 2 => Recipient, 3 => Participant, 4 => Content,
    5 => Origin, 6 => Destination, 7 => Qualifiers, 8 => About, 9 => Location,
    10 => Time, 11 => Reason, 12 => Manner, 13 => Condition, 14 => Quantity,
);
reason_tags!(reference_label_tag, read_reference_label, ReferenceLabel, "reference label";
    0 => Speaker, 1 => Addressee, 2 => Reader, 3 => SpeakerGroup, 4 => Narrator,
    5 => Named, 6 => ProForm, 7 => Described,
);
reason_tags!(placement_failure_tag, read_placement_failure, PlacementFailure, "placement failure";
    0 => NoAgent, 1 => NoIdentity, 2 => Contradicted, 3 => NoReferent, 4 => NoMembers,
);
reason_tags!(designation_failure_tag, read_designation_failure, DesignationFailure,
    "designation failure";
    0 => Uncited,
);
reason_tags!(link_failure_tag, read_link_failure, LinkFailure, "link failure";
    0 => NoWindowFact, 1 => NoPriorFact,
);
reason_tags!(diagnostic_tag, read_diagnostic, AdmissionDiagnosticKind, "admission diagnostic";
    0 => DeclaredRoleMismatch, 1 => DeclaredValueMismatch, 2 => MissingTimeAnchor,
    3 => UnresolvedTimeAnchor,
    4 => StringifiedFieldRepaired, 5 => QuoteNormalized, 6 => MissingFactLink,
    7 => AmbiguousFactLink, 8 => SelfFactLink, 9 => InvalidFactLink,
    10 => SlotQuoteNotFound, 11 => SlotQuoteAmbiguous, 12 => TimeInvalidEdtf,
    13 => TimePrecisionMismatch, 14 => TimeDurationMismatch, 15 => TimeActualAfterCreatedAt,
    16 => TimeUnsplitRange, 17 => TimeYearFromReference, 18 => UngroundedValue,
    19 => ReplacedValueDenied, 20 => AgentDesignationIgnored, 21 => TimeInvalidRecurrence,
    22 => TimeRecurringPoint, 23 => SameAsMalformed, 24 => SameAsNoEntity,
);

/// Compose reason tags are dense from 0; `MalformedTimeAt` carries a fact
/// path and is never stored.
fn write_compose_reason(out: &mut Writer, reason: ComposeReason) -> CodecResult<()> {
    let tag = match reason {
        ComposeReason::MalformedCandidate => 0,
        ComposeReason::MalformedCitation => 1,
        ComposeReason::MalformedTime => 2,
        ComposeReason::MalformedQuantity => 3,
        ComposeReason::LimitExceeded => 4,
        ComposeReason::MalformedTimeAt(_) => return Err(AssertionSetCodecError::FactPath),
        ComposeReason::SchemaMismatch => 5,
        ComposeReason::InvalidSlot => 6,
        ComposeReason::InvalidReference => 7,
        ComposeReason::DuplicateIdentity => 8,
        ComposeReason::QuoteNotFound => 9,
        ComposeReason::QuoteAmbiguous => 10,
        ComposeReason::InvalidPredicate => 11,
        ComposeReason::InvalidSource => 12,
        ComposeReason::InvalidSchema => 13,
        ComposeReason::NounPhraseDecomposition => 14,
        ComposeReason::UnsourcedDenial => 15,
        ComposeReason::SpeechAct => 16,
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
        5 => ComposeReason::SchemaMismatch,
        6 => ComposeReason::InvalidSlot,
        7 => ComposeReason::InvalidReference,
        8 => ComposeReason::DuplicateIdentity,
        9 => ComposeReason::QuoteNotFound,
        10 => ComposeReason::QuoteAmbiguous,
        11 => ComposeReason::InvalidPredicate,
        12 => ComposeReason::InvalidSource,
        13 => ComposeReason::InvalidSchema,
        14 => ComposeReason::NounPhraseDecomposition,
        15 => ComposeReason::UnsourcedDenial,
        16 => ComposeReason::SpeechAct,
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
        AdmissionReason::DuplicateIdentity => 7,
        AdmissionReason::OutOfScopeReference => 8,
        AdmissionReason::StaleReference => 9,
        AdmissionReason::InvalidLink => 10,
        AdmissionReason::InvalidTimeAnchor => 11,
        AdmissionReason::InvalidQuantityReference => 12,
        AdmissionReason::SelfRelation => 13,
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
        7 => Ok(AdmissionReason::DuplicateIdentity),
        8 => Ok(AdmissionReason::OutOfScopeReference),
        9 => Ok(AdmissionReason::StaleReference),
        10 => Ok(AdmissionReason::InvalidLink),
        11 => Ok(AdmissionReason::InvalidTimeAnchor),
        12 => Ok(AdmissionReason::InvalidQuantityReference),
        13 => Ok(AdmissionReason::SelfRelation),
        tag => Err(AssertionSetCodecError::Tag {
            section: "admit reason",
            tag,
        }),
    }
}

mod row {
    use brain_core::ids::EntityId;
    use brain_core::nodes::assertion::{
        MAX_PREDICATE_GLOSS_BYTES, MAX_PREDICATE_LEMMA_BYTES, MAX_PREDICATE_SPAN_BYTES,
        MAX_PROPERTY_NAME_BYTES, MAX_QUANTITY_UNIT_BYTES, MAX_SLOT_SPAN_BYTES,
    };
    use brain_core::nodes::{
        AnchorOffset, AnchorRelation, AssertionEntityType, AssertionKind, AssertionParts,
        AssertionPredicate, AssertionTime, Attribution, AttributionAgent, AttributionBasis,
        Circumstance, Citation, CitedValue, CreatedAt, DeclaredAgent, EntityTypeResolution,
        Fallback, IdentityRule, Link, LinkKind, Modality, Polarity, PredicateResolution,
        PropertyValues, Quantity, QuantityBound, QuantityOf, QuantityParts, QuantityRef,
        QuantitySpans, QuantityUnit, QuantityValue, Question, Recurrence, ReferenceBasis,
        ReferenceLabel, ReferenceResolution, Role, RoleReference, StateProperty, TimeAnchor, Zone,
    };
    use brain_core::time::{
        CivilDateTime, RecurrenceRule, TimePoint, TimePrecision, ZoneOffset, MAX_RULE_BYTES,
    };

    use super::{
        check_count, read_slot, slot_tag, Assertion, AssertionId, AssertionSetCodecError,
        CodecResult, DerivationGeneration, DerivationKey, Reader, SchemaGenerationId, Span,
        StructuralSlot, Value, Writer,
    };

    const MAX_FILLERS: usize = 4096;
    const MAX_ATTRIBUTION: usize = 16;
    const MAX_LINKS: usize = 32;
    const MAX_ZONE_BYTES: usize = 255;

    reason_tags!(kind_tag, read_kind, AssertionKind, "assertion kind";
        0 => Event, 1 => State,
    );
    reason_tags!(polarity_tag, read_polarity, Polarity, "polarity";
        0 => Positive, 1 => Negative,
    );
    reason_tags!(modality_tag, read_modality, Modality, "modality";
        0 => Actual, 1 => Possible, 2 => Expected, 3 => Intended, 4 => Scheduled,
        5 => Desired, 6 => Required, 7 => Permitted, 8 => Counterfactual, 9 => Recommended,
        10 => Asked,
    );
    reason_tags!(recurrence_tag, read_recurrence, Recurrence, "recurrence";
        0 => Single, 1 => Recurring,
    );
    reason_tags!(values_tag, read_values, PropertyValues, "property values";
        0 => One, 1 => Many,
    );
    reason_tags!(link_tag, read_link_kind, LinkKind, "assertion link";
        0 => Corrects, 1 => ExceptionTo, 2 => InsteadOf, 3 => PartOf, 4 => Supports,
    );
    reason_tags!(basis_tag, read_basis, AttributionBasis, "attribution basis";
        0 => Observed, 1 => Reported, 2 => Recorded, 3 => Inferred, 4 => Stated, 5 => Shared,
    );
    reason_tags!(precision_tag, read_precision, TimePrecision, "time precision";
        0 => Year, 1 => Season, 2 => Month, 3 => Week, 4 => Day, 5 => PartOfDay,
        6 => Hour, 7 => Minute, 8 => Second, 9 => Nanos, 10 => Unknown, 11 => UnknownWithinRange,
    );
    reason_tags!(anchor_tag, read_anchor_relation, AnchorRelation, "time anchor relation";
        0 => Before, 1 => After, 2 => During, 3 => Starts, 4 => Ends, 5 => Until,
    );
    reason_tags!(reference_tag, read_reference, ReferenceBasis, "time reference basis";
        0 => SaidAt, 1 => IngestedAt,
    );

    pub fn encode(row: &Assertion, out: &mut Writer) -> CodecResult<()> {
        out.put(&row.id().to_le_bytes())?;
        out.text(row.text())?;
        out.span(row.span())?;
        out.byte(kind_tag(row.kind()))?;
        out.optional(row.predicate(), write_predicate)?;
        out.count(row.roles().len())?;
        for role in row.roles() {
            out.byte(slot_tag(role.slot()))?;
            out.filler(role.filler())?;
            match role {
                Role::Content { question, .. } => out.optional(*question, write_question)?,
                Role::Qualifier { label, .. } => out.text(label)?,
                _ => {}
            }
        }
        out.count(row.circumstances().len())?;
        for circumstance in row.circumstances() {
            out.byte(slot_tag(circumstance.slot()))?;
            out.filler(circumstance.filler())?;
            if let Circumstance::Reason { purpose, .. } = circumstance {
                out.optional(*purpose, Writer::boolean)?;
            }
        }
        out.byte(polarity_tag(row.polarity()))?;
        out.byte(modality_tag(row.modality()))?;
        out.byte(recurrence_tag(row.recurrence()))?;
        out.optional(row.property(), |out, property| {
            out.text(property.name())?;
            out.byte(values_tag(property.values()))
        })?;
        out.count(row.attribution().len())?;
        for attribution in row.attribution() {
            write_attribution(out, attribution)?;
        }
        out.count(row.links().len())?;
        for link in row.links() {
            out.byte(link_tag(link.kind))?;
            out.assertion_id(link.target)?;
        }
        out.boolean(row.nested())?;
        out.put(row.schema_generation().as_bytes())?;
        match row.fallback() {
            Fallback::Declared => out.byte(0),
            Fallback::Open => out.byte(1),
            Fallback::Unstructured { created_at } => {
                out.byte(2)?;
                out.optional(created_at.as_ref(), write_created_at)
            }
        }
    }

    pub fn decode(bytes: &[u8], memory_text: &str) -> CodecResult<Assertion> {
        let mut input = Decoder {
            bytes: Reader::new(bytes),
            memory_text,
        };
        let id = input.bytes.u32_le()?;
        let text = input.text(4096)?;
        let span = input.span()?;
        let kind = read_kind(&mut input.bytes)?;
        let predicate = input.optional(Decoder::predicate)?;
        let roles = input.rows("roles", MAX_FILLERS, 3, Decoder::role)?;
        let circumstances = input.rows(
            "circumstances",
            MAX_FILLERS - roles.len(),
            3,
            Decoder::circumstance,
        )?;
        let polarity = read_polarity(&mut input.bytes)?;
        let modality = read_modality(&mut input.bytes)?;
        let recurrence = read_recurrence(&mut input.bytes)?;
        let property = input.optional(|input| {
            let name = input.text(MAX_PROPERTY_NAME_BYTES)?;
            let values = read_values(&mut input.bytes)?;
            let property = StateProperty::new(&name, values)
                .map_err(|_| AssertionSetCodecError::InvalidField("property"))?;
            if property.name() != &*name {
                return Err(AssertionSetCodecError::InvalidField("property"));
            }
            Ok(property)
        })?;
        let attribution = input.rows("attribution", MAX_ATTRIBUTION, 3, Decoder::attribution)?;
        let links = input.rows("links", MAX_LINKS, 29, |input| {
            Ok(Link {
                kind: read_link_kind(&mut input.bytes)?,
                target: input.assertion_id()?,
            })
        })?;
        let nested = input.boolean()?;
        let schema_generation = SchemaGenerationId::from_bytes(input.bytes.array32()?);
        let fallback = match input.bytes.u8()? {
            0 => Fallback::Declared,
            1 => Fallback::Open,
            2 => Fallback::Unstructured {
                created_at: input.optional(Decoder::created_at)?,
            },
            tag => return Err(invalid_tag("fallback", tag)),
        };
        if !input.bytes.is_at_end() {
            return Err(AssertionSetCodecError::TrailingBytes("row"));
        }
        Ok(Assertion::new(
            AssertionParts {
                id,
                text,
                span,
                kind,
                predicate,
                roles,
                circumstances,
                polarity,
                modality,
                recurrence,
                property,
                attribution,
                links,
                nested,
                schema_generation,
                fallback,
            },
            memory_text,
        )?)
    }

    impl Writer {
        fn boolean(&mut self, value: bool) -> CodecResult<()> {
            self.byte(u8::from(value))
        }

        fn text(&mut self, text: &str) -> CodecResult<()> {
            self.count(text.len())?;
            self.put(text.as_bytes())
        }

        fn span(&mut self, span: Span) -> CodecResult<()> {
            self.put(&span.start().to_le_bytes())?;
            self.put(&span.end().to_le_bytes())
        }

        fn assertion_id(&mut self, id: AssertionId) -> CodecResult<()> {
            self.put(&id.memory_id().to_be_bytes())?;
            self.put(&id.generation().get().to_le_bytes())?;
            self.put(&id.ordinal().to_le_bytes())
        }

        fn optional<T>(
            &mut self,
            value: Option<T>,
            encode: impl FnOnce(&mut Self, T) -> CodecResult<()>,
        ) -> CodecResult<()> {
            self.boolean(value.is_some())?;
            if let Some(value) = value {
                encode(self, value)?;
            }
            Ok(())
        }

        /// One head byte (`0` when the filler has no reference record), then
        /// the span's eight bytes only when it differs from the filler's own
        /// cited span.
        fn reference(
            &mut self,
            reference: Option<&RoleReference>,
            citation: Citation,
        ) -> CodecResult<()> {
            let Some(reference) = reference else {
                return self.byte(0);
            };
            let span_form = match (reference.span(), citation) {
                (None, _) => SpanForm::Absent,
                (Some(span), Citation::Span(cited)) if span == cited => SpanForm::Citation,
                (Some(_), _) => SpanForm::Explicit,
            };
            self.byte(reference_head(reference, span_form))?;
            match (span_form, reference.span()) {
                (SpanForm::Explicit, Some(span)) => self.span(span),
                _ => Ok(()),
            }
        }

        fn filler(&mut self, filler: &CitedValue) -> CodecResult<()> {
            match filler.citation {
                Citation::Span(span) => {
                    self.byte(0)?;
                    self.span(span)?;
                }
                Citation::Creator => self.byte(1)?,
                Citation::PrimaryAudience => self.byte(2)?,
                Citation::Inferred => self.byte(3)?,
            }
            self.optional(filler.schema_role.as_deref(), Self::text)?;
            self.reference(filler.reference.as_ref(), filler.citation)?;
            match &filler.value {
                Value::Entity {
                    id,
                    text,
                    open_type,
                } => {
                    self.byte(if open_type.is_some() { 5 } else { 0 })?;
                    self.put(&id.to_bytes())?;
                    self.optional(text.as_deref(), Self::text)?;
                    if let Some(kind) = open_type {
                        self.text(kind.base_form())?;
                        self.text(kind.definition())?;
                    }
                    Ok(())
                }
                Value::Literal(text) => {
                    self.byte(1)?;
                    self.text(text)
                }
                Value::Quantity(quantity) => {
                    self.byte(2)?;
                    write_quantity(self, quantity)
                }
                Value::Time(time) => {
                    self.byte(3)?;
                    write_time(self, time)
                }
                Value::Assertion(id) => {
                    self.byte(4)?;
                    self.assertion_id(*id)
                }
            }
        }
    }

    fn write_predicate(out: &mut Writer, predicate: &AssertionPredicate) -> CodecResult<()> {
        out.text(predicate.base_form())?;
        out.text(predicate.definition())?;
        out.optional(predicate.text(), Writer::text)?;
        out.optional(predicate.span(), Writer::span)?;
        out.text(predicate.lang())?;
        match predicate.resolution() {
            PredicateResolution::Open => out.byte(0)?,
            PredicateResolution::Declared(id) => {
                out.byte(1)?;
                out.put(&id.raw().to_le_bytes())?;
            }
        }
        out.boolean(predicate.is_symmetric())
    }

    fn write_question(out: &mut Writer, question: Question) -> CodecResult<()> {
        match question {
            Question::Whether => out.byte(0),
            Question::Which(slot) => out.put(&[1, slot_tag(slot)]),
        }
    }

    fn write_attribution(out: &mut Writer, attribution: &Attribution) -> CodecResult<()> {
        match &attribution.agent {
            AttributionAgent::Entity(id) => {
                out.byte(0)?;
                out.put(&id.to_bytes())?;
            }
            AttributionAgent::Literal(text) => {
                out.byte(1)?;
                out.text(text)?;
            }
            AttributionAgent::Creator => out.byte(2)?,
            AttributionAgent::Audience => out.byte(3)?,
            AttributionAgent::Source => out.byte(4)?,
            AttributionAgent::SegmentCreator => out.byte(5)?,
        }
        out.byte(basis_tag(attribution.basis))?;
        out.optional(attribution.span, Writer::span)
    }

    fn write_quantity(out: &mut Writer, quantity: &Quantity) -> CodecResult<()> {
        match quantity.value() {
            QuantityValue::Value(value) => {
                out.byte(0)?;
                out.text(value)?;
            }
            QuantityValue::Range { low, high } => {
                out.byte(1)?;
                out.text(low)?;
                out.text(high)?;
            }
        }
        out.text(&quantity.unit().text)?;
        out.optional(quantity.unit().code.as_deref(), Writer::text)?;
        out.text(quantity.property())?;
        out.optional(quantity.of(), |out, of| match of {
            QuantityOf::Entity(id) => {
                out.byte(0)?;
                out.put(&id.to_bytes())
            }
            QuantityOf::Role(role) => {
                out.byte(1)?;
                out.text(role)
            }
        })?;
        out.byte(match quantity.bound() {
            QuantityBound::Exact => 0,
            QuantityBound::Approximate => 1,
            QuantityBound::AtLeast => 2,
            QuantityBound::AtMost => 3,
        })?;
        out.optional(quantity.subset_of(), |out, reference| {
            out.assertion_id(reference.assertion)?;
            out.put(&reference.ordinal.to_le_bytes())
        })?;
        out.boolean(quantity.inferred())?;
        out.boolean(quantity.derived())?;
        let spans = quantity.spans();
        out.optional(spans.value, Writer::span)?;
        out.optional(spans.unit, Writer::span)?;
        out.optional(spans.of, Writer::span)
    }

    fn write_time(out: &mut Writer, time: &AssertionTime) -> CodecResult<()> {
        out.optional(time.text(), Writer::text)?;
        out.optional(time.span(), Writer::span)?;
        out.optional(time.value(), Writer::text)?;
        out.byte(precision_tag(time.precision()))?;
        write_zone(out, time.zone())?;
        out.boolean(time.approximate())?;
        out.optional(time.explanation(), |out, explanation| {
            out.text(explanation.precision)?;
            out.optional(explanation.anchor, Writer::text)?;
            out.optional(explanation.reference, |out, basis| {
                out.byte(reference_tag(basis))
            })
        })?;
        out.optional(time.anchor(), |out, anchor| {
            out.assertion_id(anchor.target())?;
            out.byte(anchor_tag(anchor.relation()))?;
            out.optional(anchor.offset(), |out, offset| match offset {
                AnchorOffset::Exact(duration) => {
                    out.byte(0)?;
                    out.text(duration)
                }
                AnchorOffset::AtMost(duration) => {
                    out.byte(1)?;
                    out.text(duration)
                }
            })
        })?;
        out.optional(time.rule(), |out, rule| out.text(&rule.to_string()))
    }

    fn write_zone(out: &mut Writer, zone: &Zone) -> CodecResult<()> {
        match zone {
            Zone::Floating => out.byte(0),
            Zone::Iana(name) => {
                out.byte(1)?;
                out.text(name)
            }
            Zone::Offset(offset) => {
                out.byte(2)?;
                out.put(&offset.seconds_east().to_le_bytes())
            }
        }
    }

    fn write_created_at(out: &mut Writer, created_at: &CreatedAt) -> CodecResult<()> {
        match created_at.value() {
            TimePoint::Instant(nanos) => {
                out.byte(0)?;
                out.put(&nanos.to_le_bytes())?;
            }
            TimePoint::Civil(civil) => {
                out.byte(1)?;
                let (year, month, day) = civil.date();
                let (hour, minute, second, nanos) = civil.clock();
                out.put(&year.to_le_bytes())?;
                out.put(&[month, day, hour, minute, second])?;
                out.put(&nanos.to_le_bytes())?;
            }
        }
        out.byte(precision_tag(created_at.precision()))?;
        out.optional(created_at.zone(), write_zone)
    }

    /// Where a stored reference record's span is.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum SpanForm {
        /// The composer cites no words.
        Absent,
        /// The words are the filler's own cited span.
        Citation,
        /// The words follow the head byte as a span.
        Explicit,
    }

    const SPAN_FORMS: [SpanForm; 3] = [SpanForm::Absent, SpanForm::Citation, SpanForm::Explicit];
    const RESOLUTIONS: usize = 2 + DeclaredAgent::ALL.len() + IdentityRule::ALL.len();

    /// The reference head byte, `1 + (label * RESOLUTIONS + resolution) * 3 + span form`:
    /// label is the [`ReferenceLabel::ALL`] index, resolution `0` unresolved,
    /// `1` composer, `2 +` the [`DeclaredAgent::ALL`] index for a declared agent,
    /// then `2 + DeclaredAgent::ALL.len() +` the [`IdentityRule::ALL`] index for
    /// an identity rule.
    fn reference_head(reference: &RoleReference, span_form: SpanForm) -> u8 {
        let label = ReferenceLabel::ALL
            .iter()
            .position(|label| *label == reference.label())
            .unwrap_or_default();
        let resolution = match reference.resolution() {
            ReferenceResolution::Generic => 0,
            ReferenceResolution::Composer => 1,
            ReferenceResolution::Declared(agent) => {
                2 + DeclaredAgent::ALL
                    .iter()
                    .position(|known| *known == agent)
                    .unwrap_or_default()
            }
            ReferenceResolution::Identity(rule) => {
                2 + DeclaredAgent::ALL.len()
                    + IdentityRule::ALL
                        .iter()
                        .position(|known| *known == rule)
                        .unwrap_or_default()
            }
        };
        let span = SPAN_FORMS
            .iter()
            .position(|form| *form == span_form)
            .unwrap_or_default();
        (1 + (label * RESOLUTIONS + resolution) * SPAN_FORMS.len() + span) as u8
    }

    fn read_reference_head(
        head: u8,
    ) -> CodecResult<(ReferenceLabel, ReferenceResolution, SpanForm)> {
        let packed = usize::from(head) - 1;
        let span_form = SPAN_FORMS[packed % SPAN_FORMS.len()];
        let packed = packed / SPAN_FORMS.len();
        let resolution = match packed % RESOLUTIONS {
            0 => ReferenceResolution::Generic,
            1 => ReferenceResolution::Composer,
            agent if agent < 2 + DeclaredAgent::ALL.len() => {
                ReferenceResolution::Declared(DeclaredAgent::ALL[agent - 2])
            }
            rule => ReferenceResolution::Identity(
                IdentityRule::ALL[rule - 2 - DeclaredAgent::ALL.len()],
            ),
        };
        let label = ReferenceLabel::ALL
            .get(packed / RESOLUTIONS)
            .copied()
            .ok_or_else(|| invalid_tag("reference", head))?;
        Ok((label, resolution, span_form))
    }

    struct Decoder<'a, 'text> {
        bytes: Reader<'a>,
        memory_text: &'text str,
    }

    impl Decoder<'_, '_> {
        fn optional<T>(
            &mut self,
            decode: impl FnOnce(&mut Self) -> CodecResult<T>,
        ) -> CodecResult<Option<T>> {
            if self.boolean()? {
                Ok(Some(decode(self)?))
            } else {
                Ok(None)
            }
        }

        fn rows<T>(
            &mut self,
            section: &'static str,
            limit: usize,
            min_width: usize,
            mut read: impl FnMut(&mut Self) -> CodecResult<T>,
        ) -> CodecResult<Vec<T>> {
            let count = self.bytes.u32_le()? as usize;
            check_count(
                section,
                count,
                limit.min(self.bytes.remaining() / min_width),
            )?;
            (0..count).map(|_| read(self)).collect()
        }

        fn boolean(&mut self) -> CodecResult<bool> {
            match self.bytes.u8()? {
                0 => Ok(false),
                1 => Ok(true),
                tag => Err(invalid_tag("boolean", tag)),
            }
        }

        fn text(&mut self, limit: usize) -> CodecResult<Box<str>> {
            let count = self.bytes.u32_le()? as usize;
            check_count("text bytes", count, limit)?;
            Ok(std::str::from_utf8(self.bytes.take(count)?)?.into())
        }

        fn span(&mut self) -> CodecResult<Span> {
            Ok(Span::new(self.bytes.u32_le()?, self.bytes.u32_le()?)?)
        }

        fn assertion_id(&mut self) -> CodecResult<AssertionId> {
            let memory = self.bytes.memory_id()?;
            let generation = DerivationGeneration::new(self.bytes.u64_le()?)?;
            Ok(DerivationKey::new(memory, generation)?.assertion_id(self.bytes.u32_le()?))
        }

        fn predicate(&mut self) -> CodecResult<AssertionPredicate> {
            let base_form = self.text(MAX_PREDICATE_LEMMA_BYTES)?;
            let definition = self.text(MAX_PREDICATE_GLOSS_BYTES)?;
            let text = self.optional(|input| input.text(MAX_PREDICATE_SPAN_BYTES))?;
            let span = self.optional(Self::span)?;
            let lang = self.text(256)?;
            let resolution = match self.bytes.u8()? {
                0 => PredicateResolution::Open,
                1 => PredicateResolution::Declared(self.bytes.u32_le()?.into()),
                tag => return Err(invalid_tag("predicate resolution", tag)),
            };
            let symmetric = self.boolean()?;
            Ok(AssertionPredicate::new(
                base_form,
                definition,
                text,
                span,
                lang,
                resolution,
                self.memory_text,
            )?
            .with_symmetric(symmetric))
        }

        fn role(&mut self) -> CodecResult<Role> {
            let slot = read_slot(&mut self.bytes)?;
            let value = self.filler()?;
            Ok(match slot {
                StructuralSlot::Subject => Role::Subject(value),
                StructuralSlot::Object => Role::Object(value),
                StructuralSlot::Recipient => Role::Recipient(value),
                StructuralSlot::Participant => Role::Participant(value),
                StructuralSlot::Content => Role::Content {
                    value,
                    question: self.optional(Self::question)?,
                },
                StructuralSlot::Origin => Role::Origin(value),
                StructuralSlot::Destination => Role::Destination(value),
                StructuralSlot::Qualifiers => Role::Qualifier {
                    label: self.text(256)?,
                    value,
                },
                StructuralSlot::About => Role::About(value),
                _ => return Err(AssertionSetCodecError::InvalidField("role slot")),
            })
        }

        fn circumstance(&mut self) -> CodecResult<Circumstance> {
            let slot = read_slot(&mut self.bytes)?;
            let value = self.filler()?;
            Ok(match slot {
                StructuralSlot::Location => Circumstance::Location(value),
                StructuralSlot::Time => Circumstance::Time(value),
                StructuralSlot::Reason => Circumstance::Reason {
                    value,
                    purpose: self.optional(Self::boolean)?,
                },
                StructuralSlot::Manner => Circumstance::Manner(value),
                StructuralSlot::Condition => Circumstance::Condition(value),
                StructuralSlot::Quantity => Circumstance::Quantity(value),
                _ => return Err(AssertionSetCodecError::InvalidField("circumstance slot")),
            })
        }

        fn question(&mut self) -> CodecResult<Question> {
            match self.bytes.u8()? {
                0 => Ok(Question::Whether),
                1 => Ok(Question::Which(read_slot(&mut self.bytes)?)),
                tag => Err(invalid_tag("question", tag)),
            }
        }

        fn filler(&mut self) -> CodecResult<CitedValue> {
            let citation = match self.bytes.u8()? {
                0 => Citation::Span(self.span()?),
                1 => Citation::Creator,
                2 => Citation::PrimaryAudience,
                3 => Citation::Inferred,
                tag => return Err(invalid_tag("citation", tag)),
            };
            let schema_role = self.optional(|input| input.text(MAX_PREDICATE_LEMMA_BYTES))?;
            let reference = self.reference(citation)?;
            let value = match self.bytes.u8()? {
                tag @ (0 | 5) => Value::Entity {
                    id: EntityId::from_bytes(self.bytes.array16()?),
                    text: self.optional(|input| input.text(MAX_SLOT_SPAN_BYTES))?,
                    open_type: if tag == 5 {
                        Some(Box::new(AssertionEntityType::new(
                            self.text(MAX_PREDICATE_LEMMA_BYTES)?,
                            self.text(MAX_PREDICATE_GLOSS_BYTES)?,
                            EntityTypeResolution::Open,
                        )?))
                    } else {
                        None
                    },
                },
                1 => Value::Literal(self.text(MAX_SLOT_SPAN_BYTES)?),
                2 => Value::Quantity(Box::new(self.quantity()?)),
                3 => Value::Time(Box::new(self.time()?)),
                4 => Value::Assertion(self.assertion_id()?),
                tag => return Err(invalid_tag("filler value", tag)),
            };
            Ok(CitedValue {
                value,
                citation,
                schema_role,
                reference,
            })
        }

        fn reference(&mut self, citation: Citation) -> CodecResult<Option<RoleReference>> {
            let head = self.bytes.u8()?;
            if head == 0 {
                return Ok(None);
            }
            let (label, resolution, span_form) = read_reference_head(head)?;
            let span = match span_form {
                SpanForm::Absent => None,
                SpanForm::Citation => match citation {
                    Citation::Span(span) => Some(span),
                    _ => return Err(invalid_tag("reference span", head)),
                },
                SpanForm::Explicit => Some(self.span()?),
            };
            Ok(Some(RoleReference::new(span, label, resolution)?))
        }

        fn attribution(&mut self) -> CodecResult<Attribution> {
            let agent = match self.bytes.u8()? {
                0 => AttributionAgent::Entity(EntityId::from_bytes(self.bytes.array16()?)),
                1 => AttributionAgent::Literal(self.text(4096)?),
                2 => AttributionAgent::Creator,
                3 => AttributionAgent::Audience,
                4 => AttributionAgent::Source,
                5 => AttributionAgent::SegmentCreator,
                tag => return Err(invalid_tag("attribution agent", tag)),
            };
            Ok(Attribution {
                agent,
                basis: read_basis(&mut self.bytes)?,
                span: self.optional(Self::span)?,
            })
        }

        fn quantity(&mut self) -> CodecResult<Quantity> {
            let value = match self.bytes.u8()? {
                0 => QuantityValue::Value(self.text(64)?),
                1 => QuantityValue::Range {
                    low: self.text(64)?,
                    high: self.text(64)?,
                },
                tag => return Err(invalid_tag("quantity value", tag)),
            };
            let parts = QuantityParts {
                value,
                unit: QuantityUnit {
                    text: self.text(MAX_QUANTITY_UNIT_BYTES)?,
                    code: self.optional(|input| input.text(MAX_QUANTITY_UNIT_BYTES))?,
                },
                property: self.text(MAX_SLOT_SPAN_BYTES)?,
                of: self.optional(|input| match input.bytes.u8()? {
                    0 => Ok(QuantityOf::Entity(EntityId::from_bytes(
                        input.bytes.array16()?,
                    ))),
                    1 => Ok(QuantityOf::Role(input.text(MAX_PREDICATE_LEMMA_BYTES)?)),
                    tag => Err(invalid_tag("quantity referent", tag)),
                })?,
                bound: match self.bytes.u8()? {
                    0 => QuantityBound::Exact,
                    1 => QuantityBound::Approximate,
                    2 => QuantityBound::AtLeast,
                    3 => QuantityBound::AtMost,
                    tag => return Err(invalid_tag("quantity bound", tag)),
                },
                subset_of: self.optional(|input| {
                    Ok(QuantityRef {
                        assertion: input.assertion_id()?,
                        ordinal: input.bytes.u16_le()?,
                    })
                })?,
                inferred: self.boolean()?,
                derived: self.boolean()?,
                spans: QuantitySpans {
                    value: self.optional(Self::span)?,
                    unit: self.optional(Self::span)?,
                    of: self.optional(Self::span)?,
                },
            };
            Ok(Quantity::new(parts, self.memory_text)?)
        }

        fn time(&mut self) -> CodecResult<AssertionTime> {
            let text = self.optional(|input| input.text(MAX_SLOT_SPAN_BYTES))?;
            let span = self.optional(Self::span)?;
            let value = self.optional(|input| input.text(MAX_SLOT_SPAN_BYTES))?;
            let precision = read_precision(&mut self.bytes)?;
            let zone = self.zone()?;
            let approximate = self.boolean()?;
            let explanation = self.optional(|input| {
                let precision = input.text(MAX_SLOT_SPAN_BYTES)?;
                let anchor = input.optional(|input| input.text(MAX_SLOT_SPAN_BYTES))?;
                let reference = input.optional(|input| read_reference(&mut input.bytes))?;
                Ok((precision, anchor, reference))
            })?;
            let anchor = self.optional(Self::time_anchor)?;
            let rule = self.optional(|input| {
                let rule = input.text(MAX_RULE_BYTES)?;
                RecurrenceRule::parse(&rule)
                    .map_err(|_| AssertionSetCodecError::InvalidField("time recurrence rule"))
            })?;
            let time = AssertionTime::new(text, span, value, precision, zone, approximate, anchor)?;
            let time = if let Some((precision, anchor, reference)) = explanation {
                time.with_explanation(precision, anchor, reference)?
            } else {
                time
            };
            let time = match rule {
                Some(rule) => time.with_rule(rule)?,
                None => time,
            };
            if time.approximate() != approximate {
                return Err(AssertionSetCodecError::InvalidField("time approximation"));
            }
            Ok(time)
        }

        fn time_anchor(&mut self) -> CodecResult<TimeAnchor> {
            let target = self.assertion_id()?;
            let relation = read_anchor_relation(&mut self.bytes)?;
            let offset = self.optional(|input| match input.bytes.u8()? {
                0 => Ok(AnchorOffset::Exact(input.text(MAX_SLOT_SPAN_BYTES)?)),
                1 => Ok(AnchorOffset::AtMost(input.text(MAX_SLOT_SPAN_BYTES)?)),
                tag => Err(invalid_tag("anchor offset", tag)),
            })?;
            Ok(TimeAnchor::new(target, relation, offset)?)
        }

        fn zone(&mut self) -> CodecResult<Zone> {
            match self.bytes.u8()? {
                0 => Ok(Zone::Floating),
                1 => Ok(Zone::Iana(self.text(MAX_ZONE_BYTES)?)),
                2 => Ok(Zone::Offset(ZoneOffset::from_seconds(
                    self.bytes.u32_le()? as i32,
                )?)),
                tag => Err(invalid_tag("zone", tag)),
            }
        }

        fn created_at(&mut self) -> CodecResult<CreatedAt> {
            let value = match self.bytes.u8()? {
                0 => TimePoint::Instant(i128::from_le_bytes(
                    self.bytes
                        .take(16)?
                        .try_into()
                        .expect("instant width checked"),
                )),
                1 => TimePoint::Civil(CivilDateTime::new(
                    self.bytes.u32_le()? as i32,
                    self.bytes.u8()?,
                    self.bytes.u8()?,
                    self.bytes.u8()?,
                    self.bytes.u8()?,
                    self.bytes.u8()?,
                    self.bytes.u32_le()?,
                )?),
                tag => return Err(invalid_tag("created_at value", tag)),
            };
            let precision = read_precision(&mut self.bytes)?;
            let zone = self.optional(Self::zone)?;
            Ok(CreatedAt::new(value, precision, zone)?)
        }
    }

    fn invalid_tag(section: &'static str, tag: u8) -> AssertionSetCodecError {
        AssertionSetCodecError::Tag { section, tag }
    }

    #[cfg(test)]
    mod modality_tests {
        use super::*;

        #[test]
        fn every_modality_including_asked_is_stored_under_its_own_tag_and_reads_back() {
            let modalities = [
                Modality::Actual,
                Modality::Possible,
                Modality::Expected,
                Modality::Intended,
                Modality::Scheduled,
                Modality::Desired,
                Modality::Required,
                Modality::Permitted,
                Modality::Counterfactual,
                Modality::Recommended,
                Modality::Asked,
            ];
            for (tag, modality) in modalities.into_iter().enumerate() {
                assert_eq!(modality_tag(modality), tag as u8, "{modality:?}");
                assert_eq!(
                    read_modality(&mut Reader::new(&[tag as u8])).unwrap(),
                    modality
                );
            }
            assert!(read_modality(&mut Reader::new(&[modalities.len() as u8])).is_err());
        }
    }

    #[cfg(test)]
    mod quantity_tests {
        use super::*;

        #[test]
        fn every_quantity_bound_is_stored_under_its_own_tag_and_reads_back() {
            let bounds = [
                QuantityBound::Exact,
                QuantityBound::Approximate,
                QuantityBound::AtLeast,
                QuantityBound::AtMost,
            ];
            for bound in bounds {
                let quantity = Quantity::new(
                    QuantityParts {
                        value: QuantityValue::Value("3".into()),
                        unit: QuantityUnit {
                            text: "Tage".into(),
                            code: None,
                        },
                        property: "notice".into(),
                        of: None,
                        bound,
                        subset_of: None,
                        inferred: false,
                        derived: false,
                        spans: QuantitySpans {
                            value: None,
                            unit: None,
                            of: None,
                        },
                    },
                    "",
                )
                .unwrap();
                let mut out = Writer {
                    bytes: Vec::new(),
                    max: 256,
                };
                write_quantity(&mut out, &quantity).unwrap();
                let mut input = Decoder {
                    bytes: Reader::new(&out.bytes),
                    memory_text: "",
                };
                assert_eq!(input.quantity().unwrap(), quantity, "{bound:?}");
            }
        }
    }

    #[cfg(test)]
    mod time_tests {
        use super::*;

        fn round_trip(time: &AssertionTime) -> AssertionTime {
            let mut out = Writer {
                bytes: Vec::new(),
                max: 256,
            };
            write_time(&mut out, time).unwrap();
            let mut input = Decoder {
                bytes: Reader::new(&out.bytes),
                memory_text: "",
            };
            input.time().unwrap()
        }

        #[test]
        fn a_stored_time_keeps_its_stated_day_or_stays_unknown() {
            // A dated clinical note and an untimed deploy log line.
            let stated = AssertionTime::new(
                None,
                None,
                Some("2034-03-02".into()),
                TimePrecision::Day,
                Zone::Floating,
                false,
                None,
            )
            .unwrap();
            let unknown = AssertionTime::new(
                None,
                None,
                None,
                TimePrecision::Unknown,
                Zone::Floating,
                false,
                None,
            )
            .unwrap();
            for time in [stated, unknown] {
                assert_eq!(round_trip(&time), time);
            }
        }
    }

    #[cfg(test)]
    mod reference_tests {
        use super::*;

        fn round_trip(reference: Option<RoleReference>, citation: Citation) -> Vec<u8> {
            let mut out = Writer {
                bytes: Vec::new(),
                max: 64,
            };
            out.reference(reference.as_ref(), citation).unwrap();
            let mut input = Decoder {
                bytes: Reader::new(&out.bytes),
                memory_text: "",
            };
            assert_eq!(input.reference(citation).unwrap(), reference);
            out.bytes
        }

        #[test]
        fn a_stored_role_keeps_its_cited_span_label_and_resolution_basis() {
            let cited = Span::new(4, 6).unwrap();
            let other = Span::new(10, 12).unwrap();
            let resolutions = [ReferenceResolution::Generic, ReferenceResolution::Composer]
                .into_iter()
                .chain(DeclaredAgent::ALL.map(ReferenceResolution::Declared))
                .chain(IdentityRule::ALL.map(ReferenceResolution::Identity));
            let mut heads = std::collections::BTreeSet::new();
            for resolution in resolutions {
                for label in ReferenceLabel::ALL {
                    let Ok(at_citation) = RoleReference::new(Some(cited), label, resolution) else {
                        continue;
                    };
                    let bytes = round_trip(Some(at_citation), Citation::Span(cited));
                    assert_eq!(
                        bytes.len(),
                        1,
                        "{label:?} {resolution:?}: span is the citation"
                    );
                    heads.insert(bytes[0]);

                    let elsewhere = RoleReference::new(Some(other), label, resolution).unwrap();
                    let bytes = round_trip(Some(elsewhere), Citation::Creator);
                    assert_eq!(bytes.len(), 9, "{label:?} {resolution:?}: explicit span");
                    heads.insert(bytes[0]);

                    let implied = RoleReference::new(None, label, resolution).unwrap();
                    let bytes = round_trip(Some(implied), Citation::Creator);
                    assert_eq!(bytes.len(), 1, "{label:?} {resolution:?}: no words");
                    heads.insert(bytes[0]);
                }
            }
            assert!(
                !heads.contains(&0),
                "0 is the head of a filler with no record"
            );
            assert_eq!(round_trip(None, Citation::Span(cited)), [0]);
        }

        #[test]
        fn an_unknown_reference_head_is_refused() {
            // Past the last label, and a span taken from a citation that has none.
            for head in [u8::MAX, 2] {
                let bytes = [head];
                let mut input = Decoder {
                    bytes: Reader::new(&bytes),
                    memory_text: "",
                };
                assert!(input.reference(Citation::Inferred).is_err(), "{head}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::assertion_derivation::{
        MAX_RECEIPT_BYTES, MAX_REFUSED_WORDS, WORST_CASE_RECEIPT_BYTES,
    };

    use super::*;

    #[test]
    fn stored_compose_reasons_and_admission_diagnostics_use_dense_unique_tags() {
        let reasons = [
            ComposeReason::MalformedCandidate,
            ComposeReason::MalformedCitation,
            ComposeReason::MalformedTime,
            ComposeReason::MalformedQuantity,
            ComposeReason::LimitExceeded,
            ComposeReason::SchemaMismatch,
            ComposeReason::InvalidSlot,
            ComposeReason::InvalidReference,
            ComposeReason::DuplicateIdentity,
            ComposeReason::QuoteNotFound,
            ComposeReason::QuoteAmbiguous,
            ComposeReason::InvalidPredicate,
            ComposeReason::InvalidSource,
            ComposeReason::InvalidSchema,
            ComposeReason::NounPhraseDecomposition,
            ComposeReason::UnsourcedDenial,
            ComposeReason::SpeechAct,
        ];
        for (tag, reason) in reasons.into_iter().enumerate() {
            let mut out = Writer {
                bytes: Vec::new(),
                max: 1,
            };
            write_compose_reason(&mut out, reason).unwrap();
            assert_eq!(out.bytes, [tag as u8], "{reason:?}");
            assert_eq!(
                read_compose_reason(&mut Reader::new(&out.bytes)).unwrap(),
                reason
            );
        }
        assert!(read_compose_reason(&mut Reader::new(&[reasons.len() as u8])).is_err());

        let diagnostics = [
            AdmissionDiagnosticKind::DeclaredRoleMismatch,
            AdmissionDiagnosticKind::DeclaredValueMismatch,
            AdmissionDiagnosticKind::MissingTimeAnchor,
            AdmissionDiagnosticKind::UnresolvedTimeAnchor,
            AdmissionDiagnosticKind::StringifiedFieldRepaired,
            AdmissionDiagnosticKind::QuoteNormalized,
            AdmissionDiagnosticKind::MissingFactLink,
            AdmissionDiagnosticKind::AmbiguousFactLink,
            AdmissionDiagnosticKind::SelfFactLink,
            AdmissionDiagnosticKind::InvalidFactLink,
            AdmissionDiagnosticKind::SlotQuoteNotFound,
            AdmissionDiagnosticKind::SlotQuoteAmbiguous,
            AdmissionDiagnosticKind::TimeInvalidEdtf,
            AdmissionDiagnosticKind::TimePrecisionMismatch,
            AdmissionDiagnosticKind::TimeDurationMismatch,
            AdmissionDiagnosticKind::TimeActualAfterCreatedAt,
            AdmissionDiagnosticKind::TimeUnsplitRange,
            AdmissionDiagnosticKind::TimeYearFromReference,
            AdmissionDiagnosticKind::UngroundedValue,
            AdmissionDiagnosticKind::ReplacedValueDenied,
            AdmissionDiagnosticKind::AgentDesignationIgnored,
            AdmissionDiagnosticKind::TimeInvalidRecurrence,
            AdmissionDiagnosticKind::TimeRecurringPoint,
            AdmissionDiagnosticKind::SameAsMalformed,
            AdmissionDiagnosticKind::SameAsNoEntity,
        ];
        for (tag, kind) in diagnostics.into_iter().enumerate() {
            assert_eq!(diagnostic_tag(kind), tag as u8, "{kind:?}");
            assert_eq!(
                read_diagnostic(&mut Reader::new(&[tag as u8])).unwrap(),
                kind
            );
        }
        assert!(read_diagnostic(&mut Reader::new(&[diagnostics.len() as u8])).is_err());
    }

    #[test]
    fn assertion_set_wal_preserves_refusal_paths_and_repair_multiplicity() {
        let memory = brain_core::MemoryId::pack(1, 1, 1);
        let key = DerivationKey::new(memory, DerivationGeneration::new(1).unwrap()).unwrap();
        let refusal = ComposeRefusal::new(
            ComposeReason::QuoteNotFound,
            "facts[0].quote".parse().unwrap(),
        );
        let compose = ComposeRows::new(
            vec![],
            vec![],
            vec![ComposeReceiptRow {
                ordinal: 1,
                outcome: ComposeDisposition::Refused(refusal.clone()),
            }],
        )
        .unwrap();
        let diagnostic = AdmissionDiagnostic {
            ordinal: 1,
            kind: AdmissionDiagnosticKind::StringifiedFieldRepaired,
            path: Some("facts[0].time".parse().unwrap()),
        };
        let admitted = AdmitRows::new(
            vec![AdmitReceiptRow {
                ordinal: 1,
                disposition: AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    refusal.reason(),
                )),
            }],
            vec![],
            vec![
                diagnostic,
                diagnostic,
                AdmissionDiagnostic {
                    ordinal: 1,
                    kind: AdmissionDiagnosticKind::SlotQuoteAmbiguous,
                    path: Some("facts[0].roles[0].quote".parse().unwrap()),
                },
                AdmissionDiagnostic {
                    ordinal: 1,
                    kind: AdmissionDiagnosticKind::SlotQuoteNotFound,
                    path: Some("facts[0].roles[1].quote".parse().unwrap()),
                },
                AdmissionDiagnostic {
                    ordinal: 1,
                    kind: AdmissionDiagnosticKind::TimeInvalidEdtf,
                    path: Some("facts[0].time.value".parse().unwrap()),
                },
                AdmissionDiagnostic {
                    ordinal: 1,
                    kind: AdmissionDiagnosticKind::TimeYearFromReference,
                    path: Some("facts[0].time.value".parse().unwrap()),
                },
            ],
        )
        .unwrap();
        let receipt = DerivationReceipt::new(
            StageState::NotRun,
            StageState::Completed(compose),
            StageState::Completed(admitted),
        )
        .unwrap();
        let schema = SchemaGenerationId::from_bytes([2; 32]);
        let rows = AssertionSetRows::new(key, 1, schema, vec![], receipt).unwrap();
        let limits = AssertionSetCodecLimits {
            max_assertions: 1,
            max_receipt_rows: 32,
            max_bytes: 4096,
        };
        let bytes = encode_assertion_set_rows(&rows, limits).unwrap();
        let decoded = decode_assertion_set_rows(&bytes, limits, "Ana arrived").unwrap();
        assert_eq!(decoded, rows);
    }

    /// The stored set of one memory whose only fact was refused by `refusal`.
    fn refused_set(refusal: ComposeRefusal) -> AssertionSetRows {
        let memory = brain_core::MemoryId::pack(1, 1, 1);
        let key = DerivationKey::new(memory, DerivationGeneration::new(1).unwrap()).unwrap();
        let reason = refusal.reason();
        let compose = ComposeRows::new(
            vec![],
            vec![],
            vec![ComposeReceiptRow {
                ordinal: 1,
                outcome: ComposeDisposition::Refused(refusal),
            }],
        )
        .unwrap();
        let admitted = AdmitRows::new(
            vec![AdmitReceiptRow {
                ordinal: 1,
                disposition: AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    reason,
                )),
            }],
            vec![],
            vec![],
        )
        .unwrap();
        let receipt = DerivationReceipt::new(
            StageState::NotRun,
            StageState::Completed(compose),
            StageState::Completed(admitted),
        )
        .unwrap();
        AssertionSetRows::new(
            key,
            1,
            SchemaGenerationId::from_bytes([2; 32]),
            vec![],
            receipt,
        )
        .unwrap()
    }

    #[test]
    fn a_refused_subjects_relation_and_words_survive_the_wal() {
        let limits = AssertionSetCodecLimits {
            max_assertions: 1,
            max_receipt_rows: 8,
            max_bytes: 4096,
        };
        for (text, relation, subject) in [
            ("She started metformin last week.", "start", "She"),
            ("You should reset the router.", "reset", "You"),
            ("Ella firmó el contrato.", "firmar", "Ella"),
        ] {
            let refusal = ComposeRefusal::unresolved(
                "facts[0].roles[0]".parse().unwrap(),
                RefusalDetail::Role(RefusedRole::new(
                    RefusedWords::new(relation),
                    StructuralSlot::Subject,
                    ReferenceLabel::ProForm,
                    RefusedWords::new(subject),
                    DesignationFailure::Uncited,
                )),
            )
            .withholding(RefusedFact::new(relation, subject).unwrap());
            let rows = refused_set(refusal);
            let bytes = encode_assertion_set_rows(&rows, limits).unwrap();
            let decoded = decode_assertion_set_rows(&bytes, limits, text).unwrap();
            assert_eq!(decoded, rows);
            let StageState::Completed(compose) = decoded.receipt().compose() else {
                panic!("the compose stage is kept: {decoded:?}");
            };
            let ComposeDisposition::Refused(kept) = &compose.outcomes()[0].outcome else {
                panic!("the refusal is kept: {decoded:?}");
            };
            let fact = kept.fact().expect("the withheld fact is kept");
            assert_eq!((fact.relation(), fact.subject()), (relation, subject));
        }
        let bare = refused_set(ComposeRefusal::new(
            ComposeReason::QuoteNotFound,
            "facts[0].quote".parse().unwrap(),
        ));
        let bytes = encode_assertion_set_rows(&bare, limits).unwrap();
        assert_eq!(
            decode_assertion_set_rows(&bytes, limits, "Ana arrived").unwrap(),
            bare
        );
    }

    #[test]
    fn a_refused_fact_with_an_unknown_tag_or_blank_words_is_refused() {
        assert!(read_refused_fact(&mut Reader::new(&[0])).unwrap().is_none());
        assert!(matches!(
            read_refused_fact(&mut Reader::new(&[2])),
            Err(AssertionSetCodecError::Tag {
                section: "refused fact",
                tag: 2
            })
        ));
        assert!(read_refused_fact(&mut Reader::new(&[1, 0, 3, b'S', b'h', b'e'])).is_err());
        assert!(read_refused_fact(&mut Reader::new(&[1, 1, 0xff, 1, b'x'])).is_err());
        assert!(read_refused_fact(&mut Reader::new(&[1, 2, b' ', b'a', 1, b'x'])).is_err());
        let fact = read_refused_fact(&mut Reader::new(&[
            1, 5, b's', b't', b'a', b'r', b't', 3, b'S', b'h', b'e',
        ]))
        .unwrap()
        .unwrap();
        assert_eq!((fact.relation(), fact.subject()), ("start", "She"));
    }

    const DETAIL_LIMITS: AssertionSetCodecLimits = AssertionSetCodecLimits {
        max_assertions: 1,
        max_receipt_rows: 8,
        max_bytes: 4096,
    };

    fn kept_refusal(rows: &AssertionSetRows) -> &ComposeRefusal {
        let StageState::Completed(compose) = rows.receipt().compose() else {
            panic!("the compose stage is kept: {rows:?}");
        };
        let ComposeDisposition::Refused(kept) = &compose.outcomes()[0].outcome else {
            panic!("the refusal is kept: {rows:?}");
        };
        kept
    }

    #[test]
    fn every_refused_role_and_link_detail_survives_the_wal() {
        let role = |relation: Option<&str>, slot, label, words: Option<&str>, cause| {
            RefusalDetail::Role(RefusedRole::new(
                relation.and_then(RefusedWords::new),
                slot,
                label,
                words.and_then(RefusedWords::new),
                cause,
            ))
        };
        let details = [
            // Retail chat "Le remboursement est allé à la cliente", cited nowhere.
            (
                "facts[0].roles[1]",
                role(
                    Some("rembourser"),
                    StructuralSlot::Object,
                    ReferenceLabel::Described,
                    Some("la cliente épuisée"),
                    DesignationFailure::Uncited,
                ),
            ),
            // Infrastructure ticket: a qualifier with no words and no relation.
            (
                "facts[0].roles[2]",
                role(
                    None,
                    StructuralSlot::Qualifiers,
                    ReferenceLabel::Described,
                    None,
                    DesignationFailure::Uncited,
                ),
            ),
            (
                "facts[0].roles[3]",
                role(
                    Some("提出"),
                    StructuralSlot::Recipient,
                    ReferenceLabel::Named,
                    Some("裁判所"),
                    DesignationFailure::Uncited,
                ),
            ),
            // Legal filing: a fact linking to no fact of its window.
            (
                "facts[0].links",
                RefusalDetail::Link(RefusedLink::new(
                    RefusedWords::new("appeal"),
                    LinkFailure::NoWindowFact,
                )),
            ),
            (
                "facts[0].links",
                RefusalDetail::Link(RefusedLink::new(None, LinkFailure::NoPriorFact)),
            ),
        ];
        for (path, detail) in details {
            let rows = refused_set(ComposeRefusal::unresolved(
                path.parse().unwrap(),
                detail.clone(),
            ));
            let bytes = encode_assertion_set_rows(&rows, DETAIL_LIMITS).unwrap();
            let decoded = decode_assertion_set_rows(&bytes, DETAIL_LIMITS, "Ana arrived").unwrap();
            assert_eq!(decoded, rows);
            let kept = kept_refusal(&decoded);
            assert_eq!(kept.reason(), ComposeReason::InvalidReference);
            assert_eq!(kept.detail(), Some(&detail));
            assert!(kept.fact().is_none(), "a detail never withholds: {kept:?}");
        }
    }

    #[test]
    fn a_refusal_detail_adds_at_most_its_two_bounded_words_to_the_record() {
        let detail = |words: Option<&str>| {
            RefusalDetail::Role(RefusedRole::new(
                words.and_then(RefusedWords::new),
                StructuralSlot::Subject,
                ReferenceLabel::Named,
                words.and_then(RefusedWords::new),
                DesignationFailure::Uncited,
            ))
        };
        let encoded = |detail| {
            encode_assertion_set_rows(
                &refused_set(ComposeRefusal::unresolved(
                    "facts[0].roles[0]".parse().unwrap(),
                    detail,
                )),
                DETAIL_LIMITS,
            )
            .unwrap()
            .len()
        };
        let longest = "é".repeat(MAX_REFUSED_WORDS);
        let bare = encoded(detail(None));
        let full = encoded(detail(Some(&longest)));
        assert!(full - bare <= 2 * MAX_REFUSED_WORDS, "{bare} -> {full}");
    }

    #[test]
    fn an_unresolved_reference_without_its_detail_is_never_stored() {
        let undetailed = refused_set(ComposeRefusal::new(
            ComposeReason::InvalidReference,
            "facts[0].roles[1]".parse().unwrap(),
        ));
        assert!(matches!(
            encode_assertion_set_rows(&undetailed, DETAIL_LIMITS),
            Err(AssertionSetCodecError::RefusalDetail)
        ));
    }

    /// The stored bytes of `refusal` with the compose reason byte before its
    /// path replaced by `reason`.
    fn with_reason_byte(refusal: ComposeRefusal, reason: u8) -> Vec<u8> {
        let path = refusal.path().to_string();
        let mut bytes = encode_assertion_set_rows(&refused_set(refusal), DETAIL_LIMITS).unwrap();
        let at = bytes
            .windows(path.len())
            .position(|window| window == path.as_bytes())
            .expect("the stored path");
        assert_eq!(usize::from(bytes[at - 1]), path.len());
        bytes[at - 2] = reason;
        bytes
    }

    #[test]
    fn a_stored_detail_disagreeing_with_its_reason_is_refused() {
        // A quote refusal carrying a detail.
        let detailed = with_reason_byte(
            ComposeRefusal::unresolved(
                "facts[0].links".parse().unwrap(),
                RefusalDetail::Link(RefusedLink::new(None, LinkFailure::NoPriorFact)),
            ),
            9,
        );
        assert!(matches!(
            decode_assertion_set_rows(&detailed, DETAIL_LIMITS, "Ana arrived"),
            Err(AssertionSetCodecError::RefusalDetail)
        ));
        // An unresolved reference carrying none.
        let bare = with_reason_byte(
            ComposeRefusal::new(
                ComposeReason::QuoteNotFound,
                "facts[0].roles[0]".parse().unwrap(),
            ),
            7,
        );
        assert!(matches!(
            decode_assertion_set_rows(&bare, DETAIL_LIMITS, "Ana arrived"),
            Err(AssertionSetCodecError::RefusalDetail)
        ));
    }

    #[test]
    fn a_truncated_or_malformed_refusal_detail_is_refused() {
        let read = |bytes: &[u8]| read_refusal_detail(&mut Reader::new(bytes));
        assert!(read(&[0]).unwrap().is_none());
        assert!(matches!(
            read(&[3]),
            Err(AssertionSetCodecError::Tag {
                section: "refusal detail",
                tag: 3
            })
        ));
        // A whole role: relation "start", subject slot, pro_form, "She",
        // uncited.
        let role = [
            1, 5, b's', b't', b'a', b'r', b't', 0, 6, 3, b'S', b'h', b'e', 0,
        ];
        let Some(RefusalDetail::Role(kept)) = read(&role).unwrap() else {
            panic!("a whole role reads back");
        };
        assert_eq!(kept.relation().map(RefusedWords::as_str), Some("start"));
        assert_eq!(kept.slot(), StructuralSlot::Subject);
        assert_eq!(kept.label(), ReferenceLabel::ProForm);
        assert_eq!(kept.words().map(RefusedWords::as_str), Some("She"));
        assert_eq!(kept.cause(), DesignationFailure::Uncited);
        // Every proper prefix is truncated.
        for end in 0..role.len() {
            assert!(read(&role[..end]).is_err(), "prefix of {end} bytes");
        }
        // Unknown slot, label and cause tags.
        for (at, tag) in [(7, 15), (8, 8), (13, 1)] {
            let mut bad = role;
            bad[at] = tag;
            assert!(
                matches!(read(&bad), Err(AssertionSetCodecError::Tag { .. })),
                "byte {at} = {tag}"
            );
        }
        // Untrimmed, blank and non-UTF-8 words.
        for words in [&b" She"[..], &b"   "[..], &[0xff_u8, 0xfe][..]] {
            let mut bad = vec![1, 0, 0, 6, words.len() as u8];
            bad.extend_from_slice(words);
            bad.push(0);
            assert!(
                matches!(read(&bad), Err(AssertionSetCodecError::RefusalWords)),
                "{words:?}"
            );
        }
        // A link with an unknown cause, and one cut before its cause.
        assert!(matches!(
            read(&[2, 0, 2]),
            Err(AssertionSetCodecError::Tag { .. })
        ));
        assert!(read(&[2, 0]).is_err());
        assert_eq!(
            read(&[2, 0, 1]).unwrap(),
            Some(RefusalDetail::Link(RefusedLink::new(
                None,
                LinkFailure::NoPriorFact
            )))
        );
    }

    #[test]
    fn stored_refusal_detail_tags_are_dense_and_unique() {
        for (tag, label) in ReferenceLabel::ALL.into_iter().enumerate() {
            assert_eq!(reference_label_tag(label), tag as u8, "{label:?}");
            assert_eq!(
                read_reference_label(&mut Reader::new(&[tag as u8])).unwrap(),
                label
            );
        }
        for (tag, cause) in PlacementFailure::ALL.into_iter().enumerate() {
            assert_eq!(placement_failure_tag(cause), tag as u8, "{cause:?}");
            assert_eq!(
                read_placement_failure(&mut Reader::new(&[tag as u8])).unwrap(),
                cause
            );
        }
        let past = PlacementFailure::ALL.len() as u8;
        assert!(read_placement_failure(&mut Reader::new(&[past])).is_err());
        for (tag, cause) in DesignationFailure::ALL.into_iter().enumerate() {
            assert_eq!(designation_failure_tag(cause), tag as u8, "{cause:?}");
            assert_eq!(
                read_designation_failure(&mut Reader::new(&[tag as u8])).unwrap(),
                cause
            );
        }
        let past = DesignationFailure::ALL.len() as u8;
        assert!(read_designation_failure(&mut Reader::new(&[past])).is_err());
        for (tag, key) in [
            None,
            Some(ReferentKeyKind::Name),
            Some(ReferentKeyKind::Description),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(referent_key_tag(key), tag as u8, "{key:?}");
            assert_eq!(
                read_referent_key(&mut Reader::new(&[tag as u8])).unwrap(),
                key
            );
        }
        assert!(matches!(
            read_referent_key(&mut Reader::new(&[3])),
            Err(AssertionSetCodecError::Tag {
                section: "referent key",
                tag: 3
            })
        ));
        for (tag, cause) in LinkFailure::ALL.into_iter().enumerate() {
            assert_eq!(link_failure_tag(cause), tag as u8, "{cause:?}");
            assert_eq!(
                read_link_failure(&mut Reader::new(&[tag as u8])).unwrap(),
                cause
            );
        }
    }

    #[test]
    fn a_self_relation_refusal_is_stored_under_its_own_tag() {
        let tag = admission_tag(AdmissionReason::SelfRelation);
        assert_eq!(tag, 13);
        assert_eq!(
            read_admission_reason(&mut Reader::new(&[tag])).unwrap(),
            AdmissionReason::SelfRelation
        );
        assert!(read_admission_reason(&mut Reader::new(&[tag + 1])).is_err());
    }

    /// The stored set of one memory with two decoded facts, ordinals 1 and 2,
    /// a refused fact, ordinal 3, and `opened` roles of the decoded facts.
    fn opened_set(opened: Vec<OpenedRole>) -> AssertionSetRows {
        let memory = brain_core::MemoryId::pack(1, 1, 1);
        let key = DerivationKey::new(memory, DerivationGeneration::new(1).unwrap()).unwrap();
        let refusal = ComposeRefusal::new(
            ComposeReason::QuoteNotFound,
            "facts[2].quote".parse().unwrap(),
        );
        let compose = ComposeRows::new(
            vec![],
            vec![],
            vec![
                ComposeReceiptRow {
                    ordinal: 1,
                    outcome: ComposeDisposition::Decoded,
                },
                ComposeReceiptRow {
                    ordinal: 2,
                    outcome: ComposeDisposition::Decoded,
                },
                ComposeReceiptRow {
                    ordinal: 3,
                    outcome: ComposeDisposition::Refused(refusal),
                },
            ],
        )
        .unwrap()
        .with_opened(opened)
        .unwrap();
        let dropped = |ordinal| AdmitReceiptRow {
            ordinal,
            disposition: AdmissionDisposition::Dropped(AdmissionReason::InvalidRoleShape),
        };
        let admitted = AdmitRows::new(
            vec![
                dropped(1),
                dropped(2),
                AdmitReceiptRow {
                    ordinal: 3,
                    disposition: AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                        ComposeReason::QuoteNotFound,
                    )),
                },
            ],
            vec![],
            vec![],
        )
        .unwrap();
        let receipt = DerivationReceipt::new(
            StageState::NotRun,
            StageState::Completed(compose),
            StageState::Completed(admitted),
        )
        .unwrap();
        AssertionSetRows::new(
            key,
            1,
            SchemaGenerationId::from_bytes([2; 32]),
            vec![],
            receipt,
        )
        .unwrap()
    }

    fn opening(
        ordinal: u32,
        path: &str,
        label: ReferenceLabel,
        key: Option<ReferentKeyKind>,
        words: Option<&str>,
        cause: PlacementFailure,
    ) -> OpenedRole {
        OpenedRole {
            ordinal,
            opening: RoleOpening::new(
                path.parse().unwrap(),
                StructuralSlot::Subject,
                label,
                key,
                words.map(|words| RefusedWords::exact(words).expect("kept words")),
                cause,
            ),
        }
    }

    fn kept_opened(rows: &AssertionSetRows) -> &[OpenedRole] {
        let StageState::Completed(compose) = rows.receipt().compose() else {
            panic!("the compose stage is kept: {rows:?}");
        };
        compose.opened()
    }

    #[test]
    fn opened_roles_survive_the_wal_with_their_key_words_and_cause() {
        let roles = vec![
            // Ops log "the standby generator tripped", no identity declared.
            opening(
                1,
                "facts[0].roles[0]",
                ReferenceLabel::Described,
                Some(ReferentKeyKind::Description),
                Some("standby generator"),
                PlacementFailure::NoIdentity,
            ),
            // Lab note naming "Schwester Jürgensen", whom the context contradicts.
            opening(
                1,
                "facts[0].roles[1]",
                ReferenceLabel::Named,
                Some(ReferentKeyKind::Name),
                Some("Schwester Jürgensen"),
                PlacementFailure::Contradicted,
            ),
            // Chat "They are so cute", kept as its words.
            opening(
                2,
                "facts[1].roles[0]",
                ReferenceLabel::ProForm,
                None,
                Some("They"),
                PlacementFailure::NoReferent,
            ),
            // Court record in Japanese: an unnamed group with no members.
            opening(
                2,
                "facts[1].roles[1]",
                ReferenceLabel::ProForm,
                None,
                Some("彼ら"),
                PlacementFailure::NoMembers,
            ),
            // A role kept with no words at all.
            opening(
                2,
                "facts[1].roles[2]",
                ReferenceLabel::ProForm,
                None,
                None,
                PlacementFailure::NoAgent,
            ),
        ];
        let rows = opened_set(roles.clone());
        let bytes = encode_assertion_set_rows(&rows, OPENED_LIMITS).unwrap();
        let decoded = decode_assertion_set_rows(&bytes, OPENED_LIMITS, "Ana arrived").unwrap();
        assert_eq!(decoded, rows);
        assert_eq!(kept_opened(&decoded), roles.as_slice());
        let none = opened_set(vec![]);
        let bytes = encode_assertion_set_rows(&none, OPENED_LIMITS).unwrap();
        let decoded = decode_assertion_set_rows(&bytes, OPENED_LIMITS, "Ana arrived").unwrap();
        assert!(kept_opened(&decoded).is_empty());
    }

    #[test]
    fn opened_roles_count_against_the_receipt_row_limit() {
        let roles = vec![opening(
            1,
            "facts[0].roles[0]",
            ReferenceLabel::Described,
            Some(ReferentKeyKind::Description),
            Some("presiding judge"),
            PlacementFailure::NoIdentity,
        )];
        // Three compose outcomes and three admit outcomes leave no row for it.
        let tight = AssertionSetCodecLimits {
            max_receipt_rows: 6,
            ..OPENED_LIMITS
        };
        assert!(matches!(
            encode_assertion_set_rows(&opened_set(roles.clone()), tight),
            Err(AssertionSetCodecError::Count {
                section: "receipt rows",
                ..
            })
        ));
        let room = AssertionSetCodecLimits {
            max_receipt_rows: 7,
            ..OPENED_LIMITS
        };
        assert!(encode_assertion_set_rows(&opened_set(roles), room).is_ok());
    }

    #[test]
    fn an_opened_key_without_words_is_never_stored() {
        let keyless = OpenedRole {
            ordinal: 1,
            opening: RoleOpening::new(
                "facts[0].roles[0]".parse().unwrap(),
                StructuralSlot::Subject,
                ReferenceLabel::Named,
                Some(ReferentKeyKind::Name),
                None,
                PlacementFailure::NoIdentity,
            ),
        };
        let mut out = Writer {
            bytes: Vec::new(),
            max: 4096,
        };
        assert!(matches!(
            write_opened_role(&mut out, &keyless),
            Err(AssertionSetCodecError::OpenedKeyWords)
        ));
    }

    #[test]
    fn a_truncated_or_malformed_opened_role_is_refused() {
        let read = |bytes: &[u8]| read_opened_role(&mut Reader::new(bytes));
        let path = b"facts[0].roles[0]";
        // Ordinal 1, the path, subject, described, description key,
        // "standby generator", no_identity.
        let mut whole = vec![1, 0, 0, 0, path.len() as u8];
        whole.extend_from_slice(path);
        let slot_at = whole.len();
        whole.extend_from_slice(&[0, 7, 2, 17]);
        whole.extend_from_slice(b"standby generator");
        let cause_at = whole.len();
        whole.push(1);
        let kept = read(&whole).unwrap();
        assert_eq!(kept.ordinal, 1);
        assert_eq!(kept.opening.key(), Some(ReferentKeyKind::Description));
        assert_eq!(
            kept.opening.words().map(RefusedWords::as_str),
            Some("standby generator")
        );
        assert_eq!(kept.opening.cause(), PlacementFailure::NoIdentity);
        for end in 0..whole.len() {
            assert!(read(&whole[..end]).is_err(), "prefix of {end} bytes");
        }
        // Unknown slot, label, key and cause tags.
        for (at, tag) in [
            (slot_at, 15),
            (slot_at + 1, 8),
            (slot_at + 2, 3),
            (cause_at, 5),
        ] {
            let mut bad = whole.clone();
            bad[at] = tag;
            assert!(
                matches!(read(&bad), Err(AssertionSetCodecError::Tag { .. })),
                "byte {at} = {tag}"
            );
        }
        // A key with no words.
        let mut keyless = whole[..slot_at + 3].to_vec();
        keyless.extend_from_slice(&[0, 1]);
        assert!(matches!(
            read(&keyless),
            Err(AssertionSetCodecError::OpenedKeyWords)
        ));
        // Kept as its words with no words is a whole row.
        let mut wordless = whole[..slot_at + 2].to_vec();
        wordless.extend_from_slice(&[0, 0, 3]);
        let kept = read(&wordless).unwrap();
        assert_eq!((kept.opening.key(), kept.opening.words()), (None, None));
        // Untrimmed, blank and non-UTF-8 words.
        for words in [&b" They"[..], &b"  "[..], &[0xc3_u8, 0x28][..]] {
            let mut bad = whole[..slot_at + 3].to_vec();
            bad.push(words.len() as u8);
            bad.extend_from_slice(words);
            bad.push(0);
            assert!(
                matches!(read(&bad), Err(AssertionSetCodecError::RefusalWords)),
                "{words:?}"
            );
        }
        // An absent or malformed fact path.
        let mut pathless = vec![1, 0, 0, 0, 0];
        pathless.extend_from_slice(&whole[slot_at..]);
        assert!(matches!(
            read(&pathless),
            Err(AssertionSetCodecError::FactPath)
        ));
        let mut misplaced = vec![1, 0, 0, 0, 9];
        misplaced.extend_from_slice(b"facts[0]x");
        misplaced.extend_from_slice(&whole[slot_at..]);
        assert!(matches!(
            read(&misplaced),
            Err(AssertionSetCodecError::FactPath)
        ));
    }

    /// The stored bytes of `rows` with the ordinal stored before `path`, the
    /// first opened role at that path, replaced by `ordinal`.
    fn with_opened_ordinal(rows: &AssertionSetRows, path: &str, ordinal: u32) -> Vec<u8> {
        let mut bytes = encode_assertion_set_rows(rows, OPENED_LIMITS).unwrap();
        let at = bytes
            .windows(path.len())
            .position(|window| window == path.as_bytes())
            .expect("the stored path");
        assert_eq!(usize::from(bytes[at - 1]), path.len());
        bytes[at - 5..at - 1].copy_from_slice(&ordinal.to_le_bytes());
        bytes
    }

    #[test]
    fn a_stored_opened_role_of_a_refused_or_missing_fact_or_out_of_order_is_refused() {
        let rows = opened_set(vec![
            opening(
                1,
                "facts[0].roles[0]",
                ReferenceLabel::ProForm,
                None,
                Some("She"),
                PlacementFailure::NoReferent,
            ),
            opening(
                2,
                "facts[1].roles[1]",
                ReferenceLabel::Described,
                Some(ReferentKeyKind::Description),
                Some("returned blender"),
                PlacementFailure::NoIdentity,
            ),
        ]);
        let decode = |bytes: &[u8]| decode_assertion_set_rows(bytes, OPENED_LIMITS, "Ana arrived");
        // Ordinal 3 was refused; ordinal 9 was never composed.
        for ordinal in [3, 9] {
            let bytes = with_opened_ordinal(&rows, "facts[1].roles[1]", ordinal);
            assert!(
                matches!(
                    decode(&bytes),
                    Err(AssertionSetCodecError::Domain(
                        DerivationError::CandidateDisposition(_)
                    ))
                ),
                "ordinal {ordinal}"
            );
        }
        // The second role stored before the first.
        let bytes = with_opened_ordinal(&rows, "facts[1].roles[1]", 0);
        assert!(matches!(
            decode(&bytes),
            Err(AssertionSetCodecError::Order("opened roles"))
        ));
    }

    const OPENED_LIMITS: AssertionSetCodecLimits = AssertionSetCodecLimits {
        max_assertions: 1,
        max_receipt_rows: 16,
        max_bytes: 4096,
    };

    const CAPPED_LIMITS: AssertionSetCodecLimits = AssertionSetCodecLimits {
        max_assertions: MAX_DERIVATION_CANDIDATES,
        max_receipt_rows: MAX_RECEIPT_ROWS,
        max_bytes: MAX_DERIVATION_RECORD_BYTES,
    };

    /// `count` roles the first decoded fact kept open as their words.
    fn many_opened(count: usize) -> Vec<OpenedRole> {
        (0..count)
            .map(|role| OpenedRole {
                ordinal: 1,
                opening: RoleOpening::new(
                    format!("facts[0].roles[{role}]").parse().unwrap(),
                    StructuralSlot::Subject,
                    ReferenceLabel::ProForm,
                    None,
                    RefusedWords::new("they"),
                    PlacementFailure::NoReferent,
                ),
            })
            .collect()
    }

    #[test]
    fn opened_roles_past_the_listed_cap_are_counted_exactly_and_never_stored() {
        for count in [
            MAX_RECEIPT_LISTED_ROWS,
            MAX_RECEIPT_LISTED_ROWS + 1,
            4096,
            4097,
        ] {
            let roles = many_opened(count);
            let rows = opened_set(roles.clone());
            let bytes = encode_assertion_set_rows(&rows, CAPPED_LIMITS).unwrap();
            let decoded = decode_assertion_set_rows(&bytes, CAPPED_LIMITS, "Ana arrived").unwrap();
            assert_eq!(decoded, rows, "{count}");
            let StageState::Completed(compose) = decoded.receipt().compose() else {
                panic!("the compose stage is kept: {decoded:?}");
            };
            assert_eq!(compose.opened().total() as usize, count);
            assert_eq!(
                kept_opened(&decoded),
                &roles[..count.min(MAX_RECEIPT_LISTED_ROWS)],
                "{count}"
            );
        }
    }

    #[test]
    fn a_stored_opened_total_below_its_listed_rows_is_refused() {
        let rows = opened_set(many_opened(2));
        let mut bytes = encode_assertion_set_rows(&rows, CAPPED_LIMITS).unwrap();
        let total = 2u32.to_le_bytes();
        let listed = 2u32.to_le_bytes();
        let at = bytes
            .windows(8)
            .rposition(|window| window[..4] == total && window[4..] == listed)
            .expect("the stored opened total and count");
        bytes[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            decode_assertion_set_rows(&bytes, CAPPED_LIMITS, "Ana arrived"),
            Err(AssertionSetCodecError::Domain(
                DerivationError::ListedTotal("opened roles")
            ))
        ));
    }

    /// The largest receipt the caps allow, every collection past its cap
    /// and every row as wide as the codec stores it.
    fn worst_case_receipt(key: DerivationKey) -> DerivationReceipt {
        let longest_path: FactFieldPath =
            "facts[511].circumstances[65535].quantity".parse().unwrap();
        let widest_words = || RefusedWords::exact(&"w".repeat(MAX_REFUSED_WORDS));
        let decoded = MAX_RECEIPT_LISTED_ROWS as u32;
        let findings = DetectFindings::new(
            (0..MAX_DETECTED_SPANS as u32)
                .map(|id| DetectedSpan {
                    id: SpanId(id),
                    label: DetectionLabelId(u16::MAX),
                    span: Span::new(id, id + 1).unwrap(),
                    score: 1.0,
                })
                .collect(),
        )
        .unwrap();
        let refusal = || {
            ComposeRefusal::unresolved(
                longest_path,
                RefusalDetail::Role(RefusedRole::new(
                    widest_words(),
                    StructuralSlot::Subject,
                    ReferenceLabel::Described,
                    widest_words(),
                    DesignationFailure::Uncited,
                )),
            )
            .withholding(
                RefusedFact::new(
                    &"r".repeat(MAX_REFUSED_WORDS),
                    &"s".repeat(MAX_REFUSED_WORDS),
                )
                .unwrap(),
            )
        };
        let ordinals = 1..=MAX_DERIVATION_CANDIDATES as u32;
        let compose = ComposeRows::new(
            vec![],
            findings
                .as_slice()
                .iter()
                .map(|finding| finding.id)
                .collect(),
            ordinals
                .clone()
                .map(|ordinal| ComposeReceiptRow {
                    ordinal,
                    outcome: if ordinal <= decoded {
                        ComposeDisposition::Decoded
                    } else {
                        ComposeDisposition::Refused(refusal())
                    },
                })
                .collect(),
        )
        .unwrap()
        .with_window_failures(
            (0..=MAX_COMPOSE_WINDOWS as u32)
                .map(|window| ComposeWindowFailure {
                    window,
                    span: Span::new(window, window + 1).unwrap(),
                    reason: ComposeFailure::Declined,
                })
                .collect(),
        )
        .unwrap()
        .with_opened(
            (0..MAX_SLOT_DOWNGRADES + 1)
                .map(|role| OpenedRole {
                    ordinal: 1,
                    opening: RoleOpening::new(
                        format!("facts[0].roles[{role}]").parse().unwrap(),
                        StructuralSlot::Subject,
                        ReferenceLabel::Described,
                        Some(ReferentKeyKind::Description),
                        widest_words(),
                        PlacementFailure::NoIdentity,
                    ),
                })
                .collect(),
        )
        .unwrap();
        let admit = AdmitRows::new(
            ordinals
                .map(|ordinal| AdmitReceiptRow {
                    ordinal,
                    disposition: if ordinal <= decoded {
                        AdmissionDisposition::Admitted(key.assertion_id(ordinal))
                    } else {
                        AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                            ComposeReason::InvalidReference,
                        ))
                    },
                })
                .collect(),
            (0..MAX_SLOT_DOWNGRADES)
                .map(|index| SlotDowngrade {
                    ordinal: 1 + (index as u32 % decoded),
                    slot: StructuralSlot::Subject,
                    filler: (index / MAX_RECEIPT_LISTED_ROWS) as u16,
                    reason: DowngradeReason::UnresolvedEntity,
                })
                .collect(),
            (0..MAX_SLOT_DOWNGRADES + 1)
                .map(|_| AdmissionDiagnostic {
                    ordinal: 1,
                    kind: AdmissionDiagnosticKind::StringifiedFieldRepaired,
                    path: Some(longest_path),
                })
                .collect(),
        )
        .unwrap();
        DerivationReceipt::new(
            StageState::Completed(findings),
            StageState::Completed(compose),
            StageState::Completed(admit),
        )
        .unwrap()
    }

    #[test]
    fn the_worst_case_receipt_fits_its_share_of_the_record_and_survives_the_wal() {
        let memory = brain_core::MemoryId::pack(1, 1, 1);
        let key = DerivationKey::new(memory, DerivationGeneration::new(1).unwrap()).unwrap();
        let receipt = worst_case_receipt(key);
        let mut out = Writer {
            bytes: Vec::new(),
            max: MAX_RECEIPT_BYTES,
        };
        ReceiptRows::new(&receipt, MAX_RECEIPT_ROWS)
            .unwrap()
            .encode(&mut out)
            .unwrap();
        assert!(
            out.bytes.len() <= WORST_CASE_RECEIPT_BYTES,
            "{} > {WORST_CASE_RECEIPT_BYTES}",
            out.bytes.len()
        );
        let decoded = decode_receipt(&out.bytes, key, MAX_RECEIPT_ROWS).unwrap();
        assert_eq!(decoded, receipt);
        let (StageState::Completed(compose), StageState::Completed(admit)) =
            (decoded.compose(), decoded.admit())
        else {
            panic!("every stage completed: {decoded:?}");
        };
        let worded = compose
            .outcomes()
            .iter()
            .filter_map(|row| row.outcome.refusal())
            .filter(|refusal| refusal.has_words())
            .count();
        assert_eq!(
            worded, MAX_RECEIPT_LISTED_ROWS,
            "only listed refusals keep words"
        );
        assert_eq!(
            compose
                .outcomes()
                .iter()
                .filter(|row| row.outcome.refusal().is_some())
                .count(),
            MAX_DERIVATION_CANDIDATES - MAX_RECEIPT_LISTED_ROWS,
            "every refusal is stored"
        );
        assert_eq!(compose.opened().len(), MAX_RECEIPT_LISTED_ROWS);
        assert_eq!(compose.opened().total() as usize, MAX_SLOT_DOWNGRADES + 1);
        assert_eq!(admit.diagnostics().len(), MAX_RECEIPT_LISTED_ROWS);
        assert_eq!(
            admit.diagnostics().total() as usize,
            MAX_SLOT_DOWNGRADES + 1
        );
    }
}
