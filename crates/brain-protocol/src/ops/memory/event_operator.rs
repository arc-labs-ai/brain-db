//! Explicit event queries and their native RECALL results.

use std::fmt;
use std::marker::PhantomData;

use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::EventInterval;
use brain_core::{EntityId, EntityTypeId, Error, PredicateId};
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_bytes::ByteBuf;

use super::{RecallRequest, TraceSpan};
use crate::ops::statement::StatementValueWire;
use crate::{WireMemoryId, WireUuid};

pub const EVENT_MAX_FILTERS_PER_KIND: usize = 32;
pub const EVENT_MAX_INTERSECT_OPERANDS: usize = 8;
pub const EVENT_MAX_WITNESSES: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventOperatorWire {
    List {
        operand: EventOperandWire,
        projection: EventProjectionWire,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_cursor"
        )]
        cursor: Option<ByteBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        page_size: Option<u32>,
    },
    CountDistinct {
        operand: EventOperandWire,
        projection: EventProjectionWire,
    },
    Intersect {
        operands: Vec<EventOperandWire>,
        projection: EventProjectionWire,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_cursor"
        )]
        cursor: Option<ByteBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        page_size: Option<u32>,
    },
    TimeWindow {
        operand: EventOperandWire,
        projection: EventProjectionWire,
        #[serde(with = "interval")]
        interval: EventInterval,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_cursor"
        )]
        cursor: Option<ByteBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        page_size: Option<u32>,
    },
}

fn deserialize_cursor<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ByteBuf>, D::Error> {
    struct CursorVisitor;

    impl Visitor<'_> for CursorVisitor {
        type Value = ByteBuf;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an opaque CBOR byte string")
        }

        fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
            Ok(ByteBuf::from(bytes))
        }

        fn visit_byte_buf<E: de::Error>(self, bytes: Vec<u8>) -> Result<Self::Value, E> {
            Ok(ByteBuf::from(bytes))
        }
    }

    deserializer.deserialize_bytes(CursorVisitor).map(Some)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventProjectionWire {
    EventId {},
    Value {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        schema_type: Option<EntityTypeId>,
    },
}

/// An exact entity identifier carried as a 16-byte CBOR byte string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventEntityIdWire(#[serde(with = "crate::cbor::byte_array16")] WireUuid);

impl From<EntityId> for EventEntityIdWire {
    fn from(id: EntityId) -> Self {
        Self(id.to_bytes())
    }
}

impl From<EventEntityIdWire> for EntityId {
    fn from(id: EventEntityIdWire) -> Self {
        Self::from_bytes(id.0)
    }
}

/// Exact filters in first-occurrence order. An empty filter list is unrestricted.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventOperandWire {
    #[serde(default, deserialize_with = "deserialize_filters")]
    entity_ids: Vec<EventEntityIdWire>,
    #[serde(default, deserialize_with = "deserialize_filters")]
    predicate_ids: Vec<PredicateId>,
}

impl EventOperandWire {
    pub fn new(
        entity_ids: impl IntoIterator<Item = EntityId>,
        predicate_ids: impl IntoIterator<Item = PredicateId>,
    ) -> Result<Self, Error> {
        Ok(Self {
            entity_ids: collect_filters(entity_ids.into_iter().map(EventEntityIdWire::from))?,
            predicate_ids: collect_filters(predicate_ids)?,
        })
    }

    pub fn entity_ids(&self) -> impl ExactSizeIterator<Item = EntityId> + '_ {
        self.entity_ids.iter().copied().map(EntityId::from)
    }

    #[must_use]
    pub fn predicate_ids(&self) -> &[PredicateId] {
        &self.predicate_ids
    }
}

fn collect_filters<T: Eq>(filters: impl IntoIterator<Item = T>) -> Result<Vec<T>, Error> {
    let mut distinct = Vec::new();
    for filter in filters {
        push_filter(&mut distinct, filter)?;
    }
    Ok(distinct)
}

fn push_filter<T: Eq>(filters: &mut Vec<T>, filter: T) -> Result<(), Error> {
    if filters.contains(&filter) {
        return Ok(());
    }
    if filters.len() == EVENT_MAX_FILTERS_PER_KIND {
        return Err(invalid_argument(format!(
            "an event operand accepts at most {EVENT_MAX_FILTERS_PER_KIND} distinct filters per kind"
        )));
    }
    filters.push(filter);
    Ok(())
}

fn deserialize_filters<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Eq,
{
    struct FilterVisitor<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de> + Eq> Visitor<'de> for FilterVisitor<T> {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence of event filter IDs")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut filters = Vec::new();
            while let Some(filter) = seq.next_element()? {
                push_filter(&mut filters, filter).map_err(<A::Error as de::Error>::custom)?;
            }
            Ok(filters)
        }
    }

    deserializer.deserialize_seq(FilterVisitor(PhantomData))
}

/// Validate event mode and its bounds against the RECALL admission ceiling.
pub fn validate_event_operator(req: &RecallRequest, max_page_size: u32) -> Result<(), Error> {
    let Some(operator) = &req.event_operator else {
        return Ok(());
    };
    if req.want.is_some() || req.resolved_cell.is_some() {
        return Err(invalid_argument(
            "event_operator cannot be combined with want or resolved_cell",
        ));
    }

    let page_size = match operator {
        EventOperatorWire::List { page_size, .. }
        | EventOperatorWire::TimeWindow { page_size, .. } => *page_size,
        EventOperatorWire::CountDistinct { .. } => None,
        EventOperatorWire::Intersect {
            operands,
            page_size,
            ..
        } => {
            if !(2..=EVENT_MAX_INTERSECT_OPERANDS).contains(&operands.len()) {
                return Err(invalid_argument(format!(
                    "event intersection requires 2..={EVENT_MAX_INTERSECT_OPERANDS} operands"
                )));
            }
            *page_size
        }
    };
    if page_size.is_some_and(|size| !(1..=max_page_size).contains(&size)) {
        return Err(invalid_argument(format!(
            "event page_size must be in 1..={max_page_size}"
        )));
    }
    Ok(())
}

fn invalid_argument(message: impl Into<String>) -> Error {
    Error::InvalidArgument(message.into())
}

mod interval {
    use super::{de, Deserialize, Deserializer, EventInterval, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct IntervalFields {
        start_unix_nanos: u64,
        end_unix_nanos: u64,
    }

    pub fn serialize<S: Serializer>(
        interval: &EventInterval,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        IntervalFields {
            start_unix_nanos: interval.start_unix_nanos(),
            end_unix_nanos: interval.end_unix_nanos(),
        }
        .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<EventInterval, D::Error> {
        let fields = IntervalFields::deserialize(deserializer)?;
        EventInterval::new(fields.start_unix_nanos, fields.end_unix_nanos)
            .map_err(de::Error::custom)
    }
}

/// Encoded as a map tagged by `status`. Decoding reads the map's fields
/// directly, so a witness's packed `u128` memory id decodes at full width.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EventResultWire {
    CompletePage {
        /// Distinct values in their canonical order.
        values: Vec<EventPageValueWire>,
        #[serde(skip_serializing_if = "Option::is_none")]
        next_cursor: Option<ByteBuf>,
    },
    CompleteCount {
        total: u64,
        witnesses: EventWitnessesWire,
        /// Additional distinct values have evidence beyond this sample.
        more_witnesses: bool,
    },
    Incomplete {
        reason: EventIncompleteReasonWire,
    },
}

impl<'de> Deserialize<'de> for EventResultWire {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        EventResultFields::deserialize(deserializer)?
            .try_into()
            .map_err(de::Error::custom)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum EventResultStatus {
    CompletePage,
    CompleteCount,
    Incomplete,
}

/// Every field any status carries; each status admits exactly its own.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EventResultFields {
    status: EventResultStatus,
    #[serde(default)]
    values: Option<Vec<EventPageValueWire>>,
    #[serde(default, deserialize_with = "deserialize_cursor")]
    next_cursor: Option<ByteBuf>,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    witnesses: Option<EventWitnessesWire>,
    #[serde(default)]
    more_witnesses: Option<bool>,
    #[serde(default)]
    reason: Option<EventIncompleteReasonWire>,
}

impl TryFrom<EventResultFields> for EventResultWire {
    type Error = String;

    fn try_from(fields: EventResultFields) -> Result<Self, String> {
        let EventResultFields {
            status,
            values,
            next_cursor,
            total,
            witnesses,
            more_witnesses,
            reason,
        } = fields;
        match status {
            EventResultStatus::CompletePage => {
                if total.is_some()
                    || witnesses.is_some()
                    || more_witnesses.is_some()
                    || reason.is_some()
                {
                    return Err("complete_page carries only values and next_cursor".into());
                }
                Ok(Self::CompletePage {
                    values: values.ok_or("complete_page requires values")?,
                    next_cursor,
                })
            }
            EventResultStatus::CompleteCount => {
                if values.is_some() || next_cursor.is_some() || reason.is_some() {
                    return Err(
                        "complete_count carries only total, witnesses and more_witnesses".into(),
                    );
                }
                Ok(Self::CompleteCount {
                    total: total.ok_or("complete_count requires total")?,
                    witnesses: witnesses.ok_or("complete_count requires witnesses")?,
                    more_witnesses: more_witnesses
                        .ok_or("complete_count requires more_witnesses")?,
                })
            }
            EventResultStatus::Incomplete => {
                if values.is_some()
                    || next_cursor.is_some()
                    || total.is_some()
                    || witnesses.is_some()
                    || more_witnesses.is_some()
                {
                    return Err("incomplete carries only reason".into());
                }
                Ok(Self::Incomplete {
                    reason: reason.ok_or("incomplete requires reason")?,
                })
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventIncompleteReasonWire {
    WorkBudgetExhausted,
    DeadlineExceeded,
    PageBudgetExhausted,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventValueWire {
    EventId {
        #[serde(with = "crate::cbor::byte_array16")]
        event_id: WireUuid,
    },
    Entity {
        entity_id: EventEntityIdWire,
    },
    Scalar {
        value: StatementValueWire,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "EventPageValueFields")]
pub struct EventPageValueWire {
    value: EventValueWire,
    witnesses: EventWitnessesWire,
}

impl EventPageValueWire {
    pub fn new(value: EventValueWire, witnesses: EventWitnessesWire) -> Result<Self, Error> {
        if witnesses.as_slice().is_empty() {
            return Err(invalid_argument("an event page value requires a witness"));
        }
        Ok(Self { value, witnesses })
    }

    #[must_use]
    pub fn value(&self) -> &EventValueWire {
        &self.value
    }

    #[must_use]
    pub fn witnesses(&self) -> &[EventWitnessWire] {
        self.witnesses.as_slice()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EventPageValueFields {
    value: EventValueWire,
    witnesses: EventWitnessesWire,
}

impl TryFrom<EventPageValueFields> for EventPageValueWire {
    type Error = Error;

    fn try_from(fields: EventPageValueFields) -> Result<Self, Error> {
        Self::new(fields.value, fields.witnesses)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<EventWitnessWire>")]
pub struct EventWitnessesWire(Vec<EventWitnessWire>);

impl EventWitnessesWire {
    #[must_use]
    pub fn as_slice(&self) -> &[EventWitnessWire] {
        &self.0
    }
}

impl TryFrom<Vec<EventWitnessWire>> for EventWitnessesWire {
    type Error = Error;

    fn try_from(witnesses: Vec<EventWitnessWire>) -> Result<Self, Error> {
        if witnesses.len() > EVENT_MAX_WITNESSES {
            return Err(invalid_argument(format!(
                "an event witness list accepts at most {EVENT_MAX_WITNESSES} entries"
            )));
        }
        Ok(Self(witnesses))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventWitnessWire {
    pub memory_id: WireMemoryId,
    pub span: TraceSpan,
}

impl From<EvidenceSpan> for EventWitnessWire {
    fn from(span: EvidenceSpan) -> Self {
        Self {
            memory_id: span.memory_id().raw(),
            span: TraceSpan::new(span.start(), span.end())
                .expect("fact evidence spans are nonempty"),
        }
    }
}
