use std::cmp::Ordering;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash, Hasher};
use std::mem::{self, size_of};
use std::ops::{Deref, DerefMut};

use super::{FrontierReservation, QueryStop, WorkBudget};

pub struct Scratch<T> {
    items: Vec<T>,
    memory: Option<FrontierReservation>,
}

impl<T> Default for Scratch<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            memory: None,
        }
    }
}

impl<T> Scratch<T> {
    fn grow(
        &mut self,
        capacity: usize,
        budget: &WorkBudget,
        optional: bool,
    ) -> Result<bool, QueryStop> {
        let bytes = capacity
            .checked_mul(size_of::<T>())
            .ok_or(QueryStop::Frontier)?;
        let memory = if optional {
            let Some(memory) = budget.try_reserve(bytes) else {
                return Ok(false);
            };
            memory
        } else {
            budget.reserve(bytes)?
        };
        let mut items = Vec::with_capacity(capacity);
        items.append(&mut self.items);
        self.items = items;
        self.memory = Some(memory);
        Ok(true)
    }

    pub fn ensure(&mut self, len: usize, budget: &WorkBudget) -> Result<(), QueryStop> {
        if len > self.items.capacity() {
            let capacity = len.max(self.items.capacity().saturating_mul(2));
            self.grow(capacity, budget, false)?;
        }
        Ok(())
    }

    pub fn push(&mut self, value: T, budget: &WorkBudget) -> Result<(), QueryStop> {
        self.ensure(self.len() + 1, budget)?;
        self.items.push(value);
        Ok(())
    }

    pub fn sample(&mut self, value: T, budget: &WorkBudget) -> bool {
        if self.len() == self.items.capacity() {
            let capacity = self.len().saturating_mul(2).max(1);
            if !matches!(self.grow(capacity, budget, true), Ok(true)) {
                return false;
            }
        }
        self.items.push(value);
        true
    }

    pub fn extend(&mut self, values: &[T], budget: &WorkBudget) -> Result<(), QueryStop>
    where
        T: Copy,
    {
        self.ensure(
            self.len()
                .checked_add(values.len())
                .ok_or(QueryStop::Frontier)?,
            budget,
        )?;
        self.items.extend_from_slice(values);
        Ok(())
    }

    pub fn pop(&mut self) -> Option<T> {
        self.items.pop()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn truncate(&mut self, len: usize) {
        self.items.truncate(len);
    }
}

pub fn sort_by<T, E>(
    items: &mut [T],
    mut compare: impl FnMut(&T, &T) -> Result<Ordering, E>,
) -> Result<(), E> {
    fn sift<T, E>(
        items: &mut [T],
        mut parent: usize,
        compare: &mut impl FnMut(&T, &T) -> Result<Ordering, E>,
    ) -> Result<(), E> {
        while parent < items.len() / 2 {
            let mut child = parent * 2 + 1;
            if child + 1 < items.len()
                && compare(&items[child], &items[child + 1])? == Ordering::Less
            {
                child += 1;
            }
            if compare(&items[parent], &items[child])? != Ordering::Less {
                break;
            }
            items.swap(parent, child);
            parent = child;
        }
        Ok(())
    }

    for parent in (0..items.len() / 2).rev() {
        sift(items, parent, &mut compare)?;
    }
    for end in (1..items.len()).rev() {
        items.swap(0, end);
        sift(&mut items[..end], 0, &mut compare)?;
    }
    Ok(())
}

impl<T> Deref for Scratch<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.items
    }
}

impl<T> DerefMut for Scratch<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.items
    }
}

impl<T> IntoIterator for Scratch<T> {
    type Item = T;
    type IntoIter = ScratchDrain<T>;

    fn into_iter(self) -> Self::IntoIter {
        ScratchDrain {
            iter: self.items.into_iter(),
            _memory: self.memory,
        }
    }
}

pub struct ScratchDrain<T> {
    iter: std::vec::IntoIter<T>,
    _memory: Option<FrontierReservation>,
}

impl<T> Iterator for ScratchDrain<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.iter.next()
    }
}

pub fn sort_by<T, E>(
    items: &mut [T],
    mut compare: impl FnMut(&T, &T) -> Result<Ordering, E>,
) -> Result<(), E> {
    for start in (0..items.len() / 2).rev() {
        sift_down(items, start, &mut compare)?;
    }
    for end in (1..items.len()).rev() {
        items.swap(0, end);
        sift_down(&mut items[..end], 0, &mut compare)?;
    }
    Ok(())
}

pub fn sift_down<T, E>(
    heap: &mut [T],
    mut parent: usize,
    mut compare: impl FnMut(&T, &T) -> Result<Ordering, E>,
) -> Result<(), E> {
    while parent < heap.len() / 2 {
        let mut child = parent * 2 + 1;
        if child + 1 < heap.len() && compare(&heap[child + 1], &heap[child])? == Ordering::Greater {
            child += 1;
        }
        if compare(&heap[child], &heap[parent])? != Ordering::Greater {
            break;
        }
        heap.swap(child, parent);
        parent = child;
    }
    Ok(())
}

const EMPTY: usize = usize::MAX;

struct Entry<T> {
    hash: u64,
    next: usize,
    value: T,
}

/// Hash chains preserve every physical row, including equal-key duplicates.
pub struct Table<T> {
    heads: Scratch<usize>,
    entries: Scratch<Entry<T>>,
    hash: RandomState,
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Self {
            heads: Scratch::default(),
            entries: Scratch::default(),
            hash: RandomState::new(),
        }
    }
}

impl<T> Table<T> {
    pub fn hash(&self, values: impl IntoIterator<Item = impl Hash>) -> u64 {
        let mut hash = self.hash.build_hasher();
        for value in values {
            value.hash(&mut hash);
        }
        hash.finish()
    }

    pub fn head(&self, hash: u64) -> usize {
        if self.heads.is_empty() {
            EMPTY
        } else {
            self.heads[slot(hash, self.heads.len())]
        }
    }

    pub fn next(
        &self,
        index: &mut usize,
        hash: u64,
        budget: &mut WorkBudget,
    ) -> Result<Option<usize>, QueryStop> {
        while let Some(entry) = self.entries.get(*index) {
            budget.charge(1)?;
            let current = mem::replace(index, entry.next);
            if entry.hash == hash {
                return Ok(Some(current));
            }
        }
        Ok(None)
    }

    pub fn get(&self, index: usize) -> &T {
        &self.entries[index].value
    }

    pub fn insert(
        &mut self,
        hash: u64,
        value: T,
        budget: &mut WorkBudget,
    ) -> Result<usize, QueryStop> {
        let index = self.entries.len();
        if index == self.heads.len() {
            let len = index.checked_mul(2).ok_or(QueryStop::Frontier)?.max(1);
            budget.charge(len.checked_add(index).ok_or(QueryStop::Work)?)?;
            let mut heads = Scratch::default();
            heads.ensure(len, budget)?;
            heads.items.resize(len, EMPTY);
            for (index, entry) in self.entries.iter_mut().enumerate() {
                entry.next = mem::replace(&mut heads[slot(entry.hash, len)], index);
            }
            self.heads = heads;
        }
        let bucket = slot(hash, self.heads.len());
        let next = self.heads[bucket];
        self.entries.push(Entry { hash, next, value }, budget)?;
        self.heads[bucket] = index;
        Ok(index)
    }

    pub fn get_mut(&mut self, index: usize) -> &mut T {
        &mut self.entries[index].value
    }

    pub fn drain(&mut self) -> impl Iterator<Item = T> + use<T> {
        self.heads = Scratch::default();
        mem::take(&mut self.entries)
            .into_iter()
            .map(|entry| entry.value)
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

fn slot(hash: u64, len: usize) -> usize {
    (hash as usize) & (len - 1)
}
