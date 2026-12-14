//! Assertion time, inspection and derivation receipt fragments.

use std::{fmt, marker::PhantomData};

use brain_core::nodes::assertion::{
    AssertionTime, FactType, Modality, Polarity, Predicate, SlotRole, SlotValue, Slots,
    MAX_EVIDENCE_SPANS,
};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, AdmitFailure, AssertionId, AssertionRowRef,
    ComposeDisposition, ComposeFailure, ComposeReason, DetectFailure, DowngradeReason,
    SchemaGenerationId, TimeRejectionPath,
};
use brain_core::time::{Span, SpanError, TimeAnchor, TimeInterval, TimePrecision};
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

pub const ASSERTION_INSPECT_MAX_ROWS: usize = 64;
pub const DERIVATION_RECEIPT_MAX_ROWS: usize = 64;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PromotedEventTime {
    #[serde(with = "assertion_id")]
    pub assertion_id: AssertionId,
    pub interval: TimeInterval,
    pub precision: TimePrecision,
    pub approximate: bool,
    quote_span: Span,
    pub anchor: TimeAnchor,
    #[serde(skip_serializing_if = "Option::is_none")]
    quote: Option<String>,
}

impl PromotedEventTime {
    /// Quote text is projected only from the authorized source utterance.
    pub fn new(
        assertion_id: AssertionId,
        interval: TimeInterval,
        precision: TimePrecision,
        approximate: bool,
        quote_span: Span,
        anchor: TimeAnchor,
        visible_source_text: Option<&str>,
    ) -> Result<Self, SpanError> {
        let quote = visible_source_text
            .map(|text| quote_span.slice(text).map(str::to_owned))
            .transpose()?;
        Ok(Self {
            assertion_id,
            interval,
            precision,
            approximate,
            quote_span,
            anchor,
            quote,
        })
    }

    pub const fn quote_span(&self) -> Span {
        self.quote_span
    }

    pub fn quote(&self) -> Option<&str> {
        self.quote.as_deref()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssertionInspectRow {
    #[serde(with = "assertion_id")]
    pub assertion_id: AssertionId,
    #[serde(with = "schema_generation_id")]
    pub schema_generation_id: SchemaGenerationId,
    pub fact_type: FactType,
    pub predicate: Predicate,
    pub reporter: Option<SlotValue>,
    evidence: BoundedRows<Span, MAX_EVIDENCE_SPANS>,
    pub slots: Slots,
    pub polarity: Polarity,
    pub modality: Modality,
    pub time: AssertionTime,
}

impl AssertionInspectRow {
    pub fn evidence(&self) -> &[Span] {
        &self.evidence.0
    }
}

impl From<AssertionRowRef<'_>> for AssertionInspectRow {
    fn from(row: AssertionRowRef<'_>) -> Self {
        let assertion = row.assertion();
        Self {
            assertion_id: row.id(),
            schema_generation_id: row.schema_generation_id(),
            fact_type: assertion.fact_type(),
            predicate: *assertion.predicate(),
            reporter: assertion.reporter().copied(),
            evidence: BoundedRows(assertion.evidence().to_vec()),
            slots: assertion.slots().clone(),
            polarity: assertion.polarity(),
            modality: assertion.modality(),
            time: assertion.time().clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AssertionInspectFields")]
pub struct AssertionInspectView {
    assertions: BoundedRows<AssertionInspectRow, ASSERTION_INSPECT_MAX_ROWS>,
    pub receipt: Option<DerivationReceiptView>,
    total_assertions: u32,
    truncated: bool,
}

impl AssertionInspectView {
    pub fn new(
        assertions: Vec<AssertionInspectRow>,
        receipt: Option<DerivationReceiptView>,
        total_assertions: u32,
    ) -> Result<Self, AssertionReadError> {
        let assertions = BoundedRows::new(assertions)?;
        let truncated = assertions.is_truncated(total_assertions)?;
        Ok(Self {
            assertions,
            receipt,
            total_assertions,
            truncated,
        })
    }

    pub fn assertions(&self) -> &[AssertionInspectRow] {
        &self.assertions.0
    }

    pub const fn total_assertions(&self) -> u32 {
        self.total_assertions
    }

    pub const fn truncated(&self) -> bool {
        self.truncated
    }
}

#[derive(Deserialize)]
struct AssertionInspectFields {
    assertions: BoundedRows<AssertionInspectRow, ASSERTION_INSPECT_MAX_ROWS>,
    receipt: Option<DerivationReceiptView>,
    total_assertions: u32,
    truncated: bool,
}

impl TryFrom<AssertionInspectFields> for AssertionInspectView {
    type Error = AssertionReadError;

    fn try_from(fields: AssertionInspectFields) -> Result<Self, Self::Error> {
        let view = Self::new(fields.assertions.0, fields.receipt, fields.total_assertions)?;
        if view.truncated != fields.truncated {
            return Err(AssertionReadError::Truncation);
        }
        Ok(view)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DerivationReceiptView {
    /// Schema identity of the settled set, including when it has no assertions.
    #[serde(with = "schema_generation_id")]
    pub schema_generation_id: SchemaGenerationId,
    pub detect: DetectReceiptView,
    pub compose: ComposeReceiptView,
    pub admit: AdmitReceiptView,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectReceiptView {
    NotRun,
    Failed(#[serde(with = "DetectFailureCodec")] DetectFailure),
    Completed {
        findings: ReceiptRows<DetectedSpanView>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposeReceiptView {
    NotRun,
    Failed(#[serde(with = "ComposeFailureCodec")] ComposeFailure),
    Completed {
        used: ReceiptRows<u32>,
        unused: ReceiptRows<u32>,
        outcomes: ReceiptRows<ComposeReceiptRowView>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmitReceiptView {
    NotRun,
    Failed(#[serde(with = "AdmitFailureCodec")] AdmitFailure),
    Completed {
        outcomes: ReceiptRows<AdmitReceiptRowView>,
        downgrades: ReceiptRows<SlotDowngradeView>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectedSpanView {
    pub id: u32,
    /// Declaration ordinal within the receipt's schema generation.
    pub label: u16,
    pub span: Span,
    pub score: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ComposeReceiptRowView {
    pub ordinal: u32,
    #[serde(with = "ComposeDispositionCodec")]
    pub outcome: ComposeDisposition,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_path: Option<TimeRejectionPath>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AdmitReceiptRowView {
    pub ordinal: u32,
    #[serde(with = "AdmissionDispositionCodec")]
    pub disposition: AdmissionDisposition,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SlotDowngradeView {
    pub ordinal: u32,
    pub role: SlotRole,
    #[serde(with = "DowngradeReasonCodec")]
    pub reason: DowngradeReason,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ReceiptFields<T>")]
#[serde(bound(deserialize = "T: Deserialize<'de>"))]
pub struct ReceiptRows<T> {
    rows: BoundedRows<T, DERIVATION_RECEIPT_MAX_ROWS>,
    total: u32,
    returned: u32,
}

impl<T> ReceiptRows<T> {
    pub fn new(rows: Vec<T>, total: u32) -> Result<Self, AssertionReadError> {
        let rows = BoundedRows::new(rows)?;
        rows.is_truncated(total)?;
        let returned = rows.0.len() as u32;
        Ok(Self {
            rows,
            total,
            returned,
        })
    }

    pub fn rows(&self) -> &[T] {
        &self.rows.0
    }

    pub const fn total(&self) -> u32 {
        self.total
    }

    pub const fn returned(&self) -> u32 {
        self.returned
    }
}

#[derive(Deserialize)]
struct ReceiptFields<T> {
    rows: BoundedRows<T, DERIVATION_RECEIPT_MAX_ROWS>,
    total: u32,
    returned: u32,
}

impl<T> TryFrom<ReceiptFields<T>> for ReceiptRows<T> {
    type Error = AssertionReadError;

    fn try_from(fields: ReceiptFields<T>) -> Result<Self, Self::Error> {
        let view = Self::new(fields.rows.0, fields.total)?;
        if view.returned != fields.returned {
            return Err(AssertionReadError::Returned);
        }
        Ok(view)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum AssertionReadError {
    #[error("read slice exceeds its limit of {limit} rows")]
    RowLimit { limit: usize },
    #[error("read slice has more rows than its total")]
    Total,
    #[error("returned count differs from the read slice length")]
    Returned,
    #[error("truncation flag differs from the read slice counts")]
    Truncation,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(transparent)]
struct BoundedRows<T, const LIMIT: usize>(Vec<T>);

impl<T, const LIMIT: usize> BoundedRows<T, LIMIT> {
    fn new(rows: Vec<T>) -> Result<Self, AssertionReadError> {
        if rows.len() > LIMIT {
            return Err(AssertionReadError::RowLimit { limit: LIMIT });
        }
        Ok(Self(rows))
    }

    fn is_truncated(&self, total: u32) -> Result<bool, AssertionReadError> {
        if self.0.len() > total as usize {
            return Err(AssertionReadError::Total);
        }
        Ok(self.0.len() < total as usize)
    }
}

impl<'de, T: Deserialize<'de>, const LIMIT: usize> Deserialize<'de> for BoundedRows<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RowsVisitor<T, const LIMIT: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const LIMIT: usize> Visitor<'de> for RowsVisitor<T, LIMIT> {
            type Value = BoundedRows<T, LIMIT>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a sequence of at most {LIMIT} rows")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let count = seq.size_hint().unwrap_or_default();
                if count > LIMIT {
                    return Err(de::Error::invalid_length(count, &self));
                }
                let mut rows = Vec::with_capacity(count);
                while rows.len() < LIMIT {
                    let Some(row) = seq.next_element()? else {
                        return Ok(BoundedRows(rows));
                    };
                    rows.push(row);
                }
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(LIMIT + 1, &self));
                }
                Ok(BoundedRows(rows))
            }
        }

        deserializer.deserialize_seq(RowsVisitor(PhantomData))
    }
}

mod assertion_id {
    use brain_core::nodes::assertion_derivation::{
        AssertionId, DerivationGeneration, DerivationKey,
    };
    use brain_core::MemoryId;
    use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Fields {
        memory_id: MemoryId,
        generation: u64,
        ordinal: u32,
    }

    pub fn serialize<S: Serializer>(id: &AssertionId, serializer: S) -> Result<S::Ok, S::Error> {
        Fields {
            memory_id: id.memory_id(),
            generation: id.generation().get(),
            ordinal: id.ordinal(),
        }
        .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<AssertionId, D::Error> {
        let fields = Fields::deserialize(deserializer)?;
        let generation = DerivationGeneration::new(fields.generation).map_err(de::Error::custom)?;
        let key = DerivationKey::new(fields.memory_id, generation).map_err(de::Error::custom)?;
        Ok(key.assertion_id(fields.ordinal))
    }
}

/// Native schema identity is a CBOR byte string of exactly 32 bytes.
pub mod schema_generation_id {
    use std::fmt;

    use brain_core::nodes::assertion_derivation::SchemaGenerationId;
    use serde::{de, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        id: &SchemaGenerationId,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(id.as_bytes())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SchemaGenerationId, D::Error> {
        struct IdVisitor;

        impl de::Visitor<'_> for IdVisitor {
            type Value = SchemaGenerationId;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 32-byte CBOR byte string")
            }

            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
                let bytes = bytes
                    .try_into()
                    .map_err(|_| E::invalid_length(bytes.len(), &self))?;
                Ok(SchemaGenerationId::from_bytes(bytes))
            }
        }

        deserializer.deserialize_bytes(IdVisitor)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "DetectFailure", rename_all = "snake_case")]
enum DetectFailureCodec {
    Deferred,
    Deadline,
    Provider,
    InvalidOutput,
    LimitExceeded,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeFailure", rename_all = "snake_case")]
enum ComposeFailureCodec {
    Deferred,
    Deadline,
    Provider,
    InvalidOutput,
    LimitExceeded,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AdmitFailure", rename_all = "snake_case")]
enum AdmitFailureCodec {
    Deferred,
    Deadline,
    StaleAttempt,
    OwnerRefused,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeReason", rename_all = "snake_case")]
enum ComposeReasonCodec {
    MalformedCandidate,
    MalformedCitation,
    MalformedTime,
    #[serde(skip)]
    MalformedTimeAt(TimeRejectionPath),
    MalformedQuantity,
    LimitExceeded,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeDisposition", rename_all = "snake_case")]
enum ComposeDispositionCodec {
    Decoded,
    Rejected(#[serde(with = "ComposeReasonCodec")] ComposeReason),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AdmissionReason", rename_all = "snake_case")]
enum AdmissionReasonCodec {
    ComposeRejected(#[serde(with = "ComposeReasonCodec")] ComposeReason),
    InvalidCitation,
    InvalidReference,
    CyclicReference,
    InvalidRoleShape,
    IncompatibleValue,
    InvalidAssertion,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AdmissionDisposition", rename_all = "snake_case")]
enum AdmissionDispositionCodec {
    Admitted(#[serde(with = "assertion_id")] AssertionId),
    Dropped(#[serde(with = "AdmissionReasonCodec")] AdmissionReason),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "DowngradeReason", rename_all = "snake_case")]
enum DowngradeReasonCodec {
    MissingEntityEvidence,
    IncompatibleEntityEvidence,
    UnresolvedEntity,
}
