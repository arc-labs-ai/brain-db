//! Operation accounting facts carried by the response envelope.

use std::{fmt, sync::Arc};

use serde::{
    de::{MapAccess, SeqAccess, Visitor},
    ser::{SerializeMap, SerializeSeq},
    Deserialize, Deserializer, Serialize, Serializer,
};
use smallvec::SmallVec;

use crate::envelope::ServerRequestId;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Receipt {
    pub op: u16,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_strict_byte_array16"
    )]
    pub namespace: Option<[u8; 16]>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_strict_byte_array16"
    )]
    pub space: Option<[u8; 16]>,
    pub server_request_id: ServerRequestId,
    pub replayed: bool,
    pub stages_us: StageTimings,
    pub total_us: u64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub memories_read: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub memories_written: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub rows_scanned: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub bytes_read: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub bytes_written: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub provider_calls: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub embed_tokens: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub cache_hits: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub cache_misses: Option<u64>,
    #[serde(default, skip_serializing_if = "ProviderUsages::is_empty")]
    pub provider_usage: ProviderUsages,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub schema_version: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub schema_decl: Option<SchemaDecl>,
    pub outcome: ReceiptOutcome,
}

fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

impl Receipt {
    #[must_use]
    pub fn new(op: u16, server_request_id: ServerRequestId, outcome: ReceiptOutcome) -> Self {
        Self {
            op,
            namespace: None,
            space: None,
            server_request_id,
            replayed: false,
            stages_us: StageTimings::default(),
            total_us: 0,
            memories_read: None,
            memories_written: None,
            rows_scanned: None,
            bytes_read: None,
            bytes_written: None,
            provider_calls: None,
            embed_tokens: None,
            cache_hits: None,
            cache_misses: None,
            provider_usage: ProviderUsages::default(),
            schema_version: None,
            schema_decl: None,
            outcome,
        }
    }

    #[must_use]
    pub fn into_replayed(mut self) -> Self {
        self.replayed = true;
        self
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReceiptOutcome {
    Ok,
    Refused { code: u16 },
    Failed { code: u16 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SchemaDecl {
    pub kind: SchemaDeclKind,
    pub id: u64,
}

#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum SchemaDeclKind {
    EntityType = 1,
    Predicate = 2,
    RelationType = 3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Stage {
    Queue,
    Admit,
    Route,
    Embed,
    Plan,
    Retrieve,
    Rank,
    Wal,
    Apply,
    Index,
    Execute,
    Respond,
}

impl Stage {
    pub const COUNT: usize = 12;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Queue,
        Self::Admit,
        Self::Route,
        Self::Embed,
        Self::Plan,
        Self::Retrieve,
        Self::Rank,
        Self::Wal,
        Self::Apply,
        Self::Index,
        Self::Execute,
        Self::Respond,
    ];
    pub const LABELS: [&str; Self::COUNT] = [
        "queue", "admit", "route", "embed", "plan", "retrieve", "rank", "wal", "apply", "index",
        "execute", "respond",
    ];
}

/// Sparse stage timings in ascending wire-stage code order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StageTimings([Option<u64>; Self::COUNT]);

impl StageTimings {
    pub const COUNT: usize = Stage::COUNT;

    #[must_use]
    pub const fn new(timings: [Option<u64>; Self::COUNT]) -> Self {
        Self(timings)
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(stage, timing)| timing.map(|micros| (stage, micros)))
    }
}

impl Serialize for StageTimings {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.iter().count()))?;
        for (stage, micros) in self.iter() {
            map.serialize_entry(&stage, &micros)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for StageTimings {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TimingsVisitor;

        impl<'de> Visitor<'de> for TimingsVisitor {
            type Value = StageTimings;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a map of stage codes to durations in microseconds")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut timings = StageTimings::default();
                while let Some((stage, micros)) = map.next_entry::<usize, u64>()? {
                    let slot = timings
                        .0
                        .get_mut(stage)
                        .ok_or_else(|| serde::de::Error::custom("unknown receipt stage"))?;
                    if slot.replace(micros).is_some() {
                        return Err(serde::de::Error::custom("duplicate receipt stage"));
                    }
                }
                Ok(timings)
            }
        }

        deserializer.deserialize_map(TimingsVisitor)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderUsage {
    pub model: ModelName,
    pub calls: u64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub prompt_tokens: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub completion_tokens: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelName(Arc<str>);

impl ModelName {
    #[must_use]
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self(name.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Serialize for ModelName {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ModelName {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer).map(Self::new)
    }
}

/// Up to four pre-aggregated model entries, stored inline.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ProviderUsages(SmallVec<[ProviderUsage; Self::CAPACITY]>);

impl ProviderUsages {
    pub const CAPACITY: usize = 4;

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn as_slice(&self) -> &[ProviderUsage] {
        &self.0
    }

    /// Append an aggregated model entry, returning it if the receipt is full.
    pub fn try_push(&mut self, usage: ProviderUsage) -> Result<(), ProviderUsage> {
        if self.0.len() == Self::CAPACITY {
            return Err(usage);
        }
        self.0.push(usage);
        Ok(())
    }
}

impl Serialize for ProviderUsages {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for usage in &self.0 {
            seq.serialize_element(usage)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for ProviderUsages {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UsagesVisitor;

        impl<'de> Visitor<'de> for UsagesVisitor {
            type Value = ProviderUsages;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("one to four provider usage entries")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut usages = ProviderUsages::default();
                while let Some(usage) = seq.next_element()? {
                    usages
                        .try_push(usage)
                        .map_err(|_| serde::de::Error::invalid_length(5, &self))?;
                }
                if usages.is_empty() {
                    return Err(serde::de::Error::invalid_length(0, &self));
                }
                Ok(usages)
            }
        }

        deserializer.deserialize_seq(UsagesVisitor)
    }
}
