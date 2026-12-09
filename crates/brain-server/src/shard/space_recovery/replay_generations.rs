//! The generations a startup replay holds open, one per space slot, at most as
//! many as the shard keeps spaces resident.
//!
//! A generation stays open across the replay so interleaved spaces in the WAL
//! open each generation once. When the bound is reached the least recently
//! used generation is closed before another is admitted, and a later record
//! for it opens it again. Every generation still held is closed by
//! [`ReplayGenerations::close_all`], in slot order.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use super::{ReplayGeneration, SlotKey};

pub struct ReplayGenerations {
    bound: NonZeroUsize,
    held: BTreeMap<SlotKey, Held>,
    recency: BTreeMap<u64, SlotKey>,
    clock: u64,
}

struct Held {
    used: u64,
    generation: ReplayGeneration,
}

impl ReplayGenerations {
    pub fn new(bound: NonZeroUsize) -> Self {
        Self {
            bound,
            held: BTreeMap::new(),
            recency: BTreeMap::new(),
            clock: 0,
        }
    }

    /// The generation held for `key`, now the most recently used.
    pub fn get_mut(&mut self, key: &SlotKey) -> Option<&mut ReplayGeneration> {
        let held = self.held.get_mut(key)?;
        self.recency.remove(&held.used);
        self.clock += 1;
        held.used = self.clock;
        self.recency.insert(held.used, *key);
        Some(&mut held.generation)
    }

    /// Closes the generation held for `key`, if one is.
    pub fn close(&mut self, key: &SlotKey) {
        if let Some(held) = self.held.remove(key) {
            self.recency.remove(&held.used);
            held.generation.close();
        }
    }

    /// Holds `generation` for `key` as the most recently used. At the bound,
    /// the least recently used generation is closed first.
    pub fn admit(&mut self, key: SlotKey, generation: ReplayGeneration) -> &mut ReplayGeneration {
        self.close(&key);
        if self.held.len() >= self.bound.get() {
            if let Some((_, oldest)) = self.recency.pop_first() {
                if let Some(evicted) = self.held.remove(&oldest) {
                    evicted.generation.close();
                }
            }
        }
        self.clock += 1;
        self.recency.insert(self.clock, key);
        &mut self
            .held
            .entry(key)
            .or_insert(Held {
                used: self.clock,
                generation,
            })
            .generation
    }

    /// Closes every held generation, in slot order.
    pub fn close_all(&mut self) {
        self.recency.clear();
        for held in std::mem::take(&mut self.held).into_values() {
            held.generation.close();
        }
    }

    /// Every held generation, in slot order, without changing recency.
    #[cfg(test)]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut ReplayGeneration> {
        self.held.values_mut().map(|held| &mut held.generation)
    }

    /// How many generations are held.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.held.len()
    }
}
