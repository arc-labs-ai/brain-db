use std::cmp::Ordering;

use crate::query::{NullOrder, SortDirection, SortKey};

use super::runner::{payload_bytes, value, Engine, Pull};
use super::scratch::{sift_down, Scratch};
use super::{
    identity, FrontierReservation, PhysicalRowPlan, PullError, PulledRow, QueryFault, RowIdentity,
    RowPull, RowStep, Scalar, WorkBudget,
};

pub fn scalar_order(left: &Scalar, right: &Scalar, key: SortKey) -> Result<Ordering, PullError> {
    left.require_derived()?;
    right.require_derived()?;
    left.scalar_type().require(right.scalar_type())?;
    let null = match key.nulls {
        NullOrder::First => Ordering::Less,
        NullOrder::Last => Ordering::Greater,
    };
    Ok(match (left.is_null(), right.is_null()) {
        (true, true) => Ordering::Equal,
        (true, false) => null,
        (false, true) => null.reverse(),
        (false, false) => {
            let order = left.compare(right)?.expect("non-null ordered fields");
            match key.direction {
                SortDirection::Ascending => order,
                SortDirection::Descending => order.reverse(),
            }
        }
    })
}

/// The complete position of a row in a declared exact order.
pub struct PagePosition {
    values: Scratch<Scalar>,
    member: RowIdentity,
    proof: super::provenance::Proof,
    _payload: FrontierReservation,
}

impl PagePosition {
    pub fn new(
        row: &PulledRow,
        keys: &[SortKey],
        budget: &mut WorkBudget,
    ) -> Result<Self, PullError> {
        let mut payload = budget.reserve(0)?;
        let mut values = Scratch::default();
        values.ensure(keys.len(), budget)?;
        for key in keys {
            budget.charge(1)?;
            let value = value(row.row(), key.var)?;
            value.require_derived()?;
            payload.grow(payload_bytes(value))?;
            values.push(value.clone(), budget)?;
        }
        let identity = row.row().identity();
        if let RowIdentity::Derived(bytes) = identity {
            payload.grow(bytes.len())?;
        }
        Ok(Self {
            values,
            member: identity.clone(),
            proof: row.proof.clone(),
            _payload: payload,
        })
    }

    pub fn compare(
        &self,
        other: &Self,
        keys: &[SortKey],
        budget: &mut WorkBudget,
    ) -> Result<Ordering, PullError> {
        if self.values.len() != keys.len() || other.values.len() != keys.len() {
            return Err(QueryFault::SourceContract.into());
        }
        for ((left, right), &key) in self.values.iter().zip(other.values.iter()).zip(keys) {
            budget.charge(1)?;
            let order = scalar_order(left, right, key)?;
            if order != Ordering::Equal {
                return Ok(order);
            }
        }
        budget.charge(1)?;
        let member = identity::compare(&self.member, &other.member);
        if member != Ordering::Equal {
            return Ok(member);
        }
        self.proof
            .compare_required(&other.proof, budget)
            .map_err(Into::into)
    }
}

fn compare(
    left: &PulledRow,
    right: &PulledRow,
    keys: &[SortKey],
    canonical: bool,
    budget: &mut WorkBudget,
) -> Result<Ordering, PullError> {
    for &key in keys {
        budget.charge(1)?;
        let order = scalar_order(
            value(left.row(), key.var)?,
            value(right.row(), key.var)?,
            key,
        )?;
        if order != Ordering::Equal {
            return Ok(order);
        }
    }
    budget.charge(1)?;
    let member = identity::compare(left.row().identity(), right.row().identity());
    if member == Ordering::Equal && canonical {
        left.proof
            .compare_required(&right.proof, budget)
            .map_err(Into::into)
    } else {
        Ok(member)
    }
}

pub fn open<'a>(
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    keys: &'a [SortKey],
    limit: Option<usize>,
    budget: &mut WorkBudget,
) -> Result<Pull<'a>, PullError> {
    let source = &plan.inputs()[0];
    let mut input = engine.open(source, budget)?;
    if !engine.is_required() && (keys.is_empty() || keys == source.contract().order()) {
        let mut remaining = limit;
        return Pull::new(
            move |budget: &mut WorkBudget| {
                if remaining == Some(0) {
                    return Ok(RowStep::Exhausted);
                }
                let step = input.pull(budget)?;
                if let (RowStep::Row(_), Some(remaining)) = (&step, &mut remaining) {
                    *remaining -= 1;
                }
                Ok(step)
            },
            budget,
        );
    }
    sort(input, keys, limit, engine.is_required(), budget)
}

pub fn sort<'a>(
    mut input: Pull<'a>,
    keys: &'a [SortKey],
    limit: Option<usize>,
    canonical: bool,
    budget: &WorkBudget,
) -> Result<Pull<'a>, PullError> {
    let mut heap = Scratch::<PulledRow>::default();
    let mut ready = false;
    Pull::new(
        move |budget: &mut WorkBudget| {
            if !ready {
                loop {
                    let row = match input.pull(budget)? {
                        RowStep::Row(row) => row,
                        RowStep::Exhausted => break,
                        stopped @ RowStep::Stopped(_) => return Ok(stopped),
                    };
                    if limit == Some(heap.len()) {
                        if compare(&row, &heap[0], keys, canonical, budget)? == Ordering::Less {
                            heap[0] = row;
                            let len = heap.len();
                            sift_down(&mut heap[..len], 0, |left, right| {
                                compare(left, right, keys, canonical, budget)
                            })?;
                        }
                    } else {
                        let mut child = heap.len();
                        heap.push(row, budget)?;
                        while child > 0 {
                            let parent = (child - 1) / 2;
                            if compare(&heap[child], &heap[parent], keys, canonical, budget)?
                                != Ordering::Greater
                            {
                                break;
                            }
                            heap.swap(child, parent);
                            child = parent;
                        }
                    }
                }
                // The maximum moves to the high end. Pulling from the low end of
                // the resulting order needs neither another heap nor a row copy.
                for end in (1..heap.len()).rev() {
                    heap.swap(0, end);
                    sift_down(&mut heap[..end], 0, |left, right| {
                        compare(left, right, keys, canonical, budget)
                    })?;
                }
                heap.reverse();
                ready = true;
            }
            Ok(heap.pop().map_or(RowStep::Exhausted, RowStep::Row))
        },
        budget,
    )
}
