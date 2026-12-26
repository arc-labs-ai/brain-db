use std::cmp::Ordering;

use crate::query::{NullOrder, SortDirection, SortKey};

use super::runner::{value, Engine, Pull};
use super::scratch::Scratch;
use super::{
    identity, PhysicalRowPlan, PullError, PulledRow, RowPull, RowStep, Scalar, WorkBudget,
};

pub fn scalar_order(left: &Scalar, right: &Scalar, key: SortKey) -> Result<Ordering, PullError> {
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

fn compare(
    left: &PulledRow,
    right: &PulledRow,
    keys: &[SortKey],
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
    Ok(identity::compare(
        left.row().identity(),
        right.row().identity(),
    ))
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
    if keys.is_empty() || keys == source.contract().order() {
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
    sort(input, keys, limit, budget)
}

pub fn sort<'a>(
    mut input: Pull<'a>,
    keys: &'a [SortKey],
    limit: Option<usize>,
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
                        if compare(&row, &heap[0], keys, budget)? == Ordering::Less {
                            heap[0] = row;
                            let len = heap.len();
                            sift_down(&mut heap, len, keys, budget)?;
                        }
                    } else {
                        let mut child = heap.len();
                        heap.push(row, budget)?;
                        while child > 0 {
                            let parent = (child - 1) / 2;
                            if compare(&heap[child], &heap[parent], keys, budget)?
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
                    sift_down(&mut heap, end, keys, budget)?;
                }
                heap.reverse();
                ready = true;
            }
            Ok(heap.pop().map_or(RowStep::Exhausted, RowStep::Row))
        },
        budget,
    )
}

fn sift_down(
    heap: &mut [PulledRow],
    len: usize,
    keys: &[SortKey],
    budget: &mut WorkBudget,
) -> Result<(), PullError> {
    let mut parent = 0;
    while parent < len / 2 {
        let mut child = parent * 2 + 1;
        if child + 1 < len
            && compare(&heap[child + 1], &heap[child], keys, budget)? == Ordering::Greater
        {
            child += 1;
        }
        if compare(&heap[child], &heap[parent], keys, budget)? != Ordering::Greater {
            break;
        }
        heap.swap(child, parent);
        parent = child;
    }
    Ok(())
}
