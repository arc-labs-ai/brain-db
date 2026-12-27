use std::cmp::Ordering;

use crate::query::{IdentityType, ScalarType, TimeAxis};

use super::scratch::Scratch;
use super::{QueryStop, RowIdentity, Scalar, WorkBudget};

pub fn compare(left: &RowIdentity, right: &RowIdentity) -> Ordering {
    match (left, right) {
        (RowIdentity::Stored(left), RowIdentity::Stored(right)) => {
            version_key(*left).cmp(&version_key(*right))
        }
        (RowIdentity::Derived(left), RowIdentity::Derived(right)) => left.cmp(right),
        (RowIdentity::Stored(_), RowIdentity::Derived(_)) => Ordering::Less,
        (RowIdentity::Derived(_), RowIdentity::Stored(_)) => Ordering::Greater,
    }
}

fn version_key(row: crate::query::VersionedRow) -> (u8, [u8; 16], brain_metadata::RecordStamp) {
    (kind(row.kind), row.id, row.recorded_from)
}

pub enum IdentityDomain {
    Join = 0,
    Path = 1,
    Distinct = 2,
    Aggregate = 3,
    Rank = 4,
    Binding = 5,
}

/// A length-delimited identity within the execution's pinned scope.
pub struct Identity(Scratch<u8>);

impl Identity {
    pub fn new(domain: IdentityDomain, budget: &WorkBudget) -> Result<Self, QueryStop> {
        let mut bytes = Scratch::default();
        bytes.push(domain as u8, budget)?;
        Ok(Self(bytes))
    }

    fn append(&mut self, bytes: &[u8], budget: &WorkBudget) -> Result<(), QueryStop> {
        self.0.extend(bytes, budget)
    }

    fn variable(&mut self, bytes: &[u8], budget: &WorkBudget) -> Result<(), QueryStop> {
        self.append(&(bytes.len() as u64).to_be_bytes(), budget)?;
        self.append(bytes, budget)
    }

    pub fn row(&mut self, identity: &RowIdentity, budget: &WorkBudget) -> Result<(), QueryStop> {
        match identity {
            RowIdentity::Stored(row) => {
                self.append(&[0, kind(row.kind)], budget)?;
                self.append(&row.id, budget)?;
                let stamp = row.recorded_from;
                let (wal, ordinal) = stamp.wal_order();
                self.append(&stamp.recorded_at().to_be_bytes(), budget)?;
                self.append(&wal.to_be_bytes(), budget)?;
                self.append(&ordinal.to_be_bytes(), budget)
            }
            RowIdentity::Derived(bytes) => {
                self.append(&[1], budget)?;
                self.variable(bytes, budget)
            }
        }
    }

    pub fn scalar(&mut self, value: &Scalar, budget: &WorkBudget) -> Result<(), QueryStop> {
        self.append(&type_tag(value.scalar_type()), budget)?;
        let presence = match value {
            Scalar::Null(_) => 0,
            Scalar::MissingTime(_, _) => 2,
            _ => 1,
        };
        self.append(&[presence], budget)?;
        match value {
            Scalar::Null(_) | Scalar::MissingTime(_, _) => Ok(()),
            Scalar::Bool(value) => self.append(&[u8::from(*value)], budget),
            Scalar::Integer(value) => self.append(&value.to_be_bytes(), budget),
            Scalar::Unsigned(value) | Scalar::Time(_, value) => {
                self.append(&value.to_be_bytes(), budget)
            }
            Scalar::Float(value) => self.append(&value.get().to_bits().to_be_bytes(), budget),
            Scalar::Text(value) => self.variable(value.as_bytes(), budget),
            Scalar::Bytes(value) => self.variable(value, budget),
            Scalar::Identity(_, value) => self.append(value, budget),
            Scalar::Interval(range) => {
                let (start, end) = range.bounds();
                for bound in [start, end] {
                    self.append(&[u8::from(bound.is_some())], budget)?;
                    if let Some(value) = bound {
                        self.append(&value.to_be_bytes(), budget)?;
                    }
                }
                Ok(())
            }
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

fn kind(kind: IdentityType) -> u8 {
    match kind {
        IdentityType::Entity => 0,
        IdentityType::Relation => 1,
        IdentityType::Claim => 2,
        IdentityType::Memory => 3,
        IdentityType::Occurrence => 4,
    }
}

fn axis(axis: TimeAxis) -> u8 {
    match axis {
        TimeAxis::Record => 0,
        TimeAxis::Valid => 1,
        TimeAxis::Event => 2,
        TimeAxis::SaidAt => 3,
        TimeAxis::Asserted => 4,
    }
}

pub fn type_tag(kind_type: ScalarType) -> [u8; 2] {
    match kind_type {
        ScalarType::Bool => [0, 0],
        ScalarType::Integer => [1, 0],
        ScalarType::Unsigned => [2, 0],
        ScalarType::Float => [3, 0],
        ScalarType::Text => [4, 0],
        ScalarType::Bytes => [5, 0],
        ScalarType::Identity(ty) => [6, kind(ty)],
        ScalarType::Time(ty) => [7, axis(ty)],
        ScalarType::Interval(ty) => [8, axis(ty)],
    }
}
