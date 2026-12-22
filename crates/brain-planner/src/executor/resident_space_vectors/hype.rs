//! Resident answered-question vectors (HyPE) for one generation.
//!
//! Each row is one question a source memory answers, quantized at the
//! statement-vector width under one embedding model, with its cosines to the
//! source's contrast questions; the set holds each source's contrast
//! questions once, quantized alike. The set warms once from
//! the generation's stored rows; a source's questions are replaced or removed
//! as its derivations commit or it is hard-forgotten, and changes that arrive
//! while the set warms are applied when it publishes. It holds at most the
//! warm cap's rows; a generation with more is `OverCapacity` and scores
//! nothing. A retired generation releases its rows and never warms again.
//! A reader that needs the questions waits for the warm in progress through
//! a `VectorWarmWait`, which resolves the moment the set leaves warming.
//! Mutations and scoring run on the blocking pool; the executor only calls
//! admission.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::mem::size_of;
use std::num::NonZeroUsize;

use brain_core::nodes::assertion_derivation::MAX_CONTRAST_QUESTIONS;
use brain_core::{MemoryId, StatementId};
use parking_lot::RwLock;

use super::super::statement_vector_codec::{score, QuantizedVector, StatementVectorWidth};
use super::warm_readiness::{VectorSetReadiness, WarmSettle};

/// One stored question vector of `source`.
pub struct HypeRow {
    source: MemoryId,
    id: StatementId,
    model: [u8; 16],
    vector: QuantizedVector,
    contrast: ContrastCosines,
    contrast_vectors: Vec<QuantizedVector>,
}

impl HypeRow {
    pub fn new(
        source: MemoryId,
        id: StatementId,
        model: [u8; 16],
        vector: QuantizedVector,
    ) -> Self {
        Self {
            source,
            id,
            model,
            vector,
            contrast: ContrastCosines::default(),
            contrast_vectors: Vec::new(),
        }
    }

    /// The source's contrast questions at the question's width: the first
    /// [`MAX_CONTRAST_QUESTIONS`] of that width, and the question's cosine to
    /// each.
    #[must_use]
    pub fn with_contrast(mut self, contrast: Vec<QuantizedVector>) -> Self {
        let width = self.vector.values().len();
        self.contrast_vectors = contrast
            .into_iter()
            .filter(|vector| vector.values().len() == width)
            .take(MAX_CONTRAST_QUESTIONS)
            .collect();
        let cosines: Vec<f32> = self
            .contrast_vectors
            .iter()
            .map(|other| score(self.vector.values(), self.vector.scale(), other).clamp(-1.0, 1.0))
            .collect();
        self.contrast = ContrastCosines::new(&cosines);
        self
    }
}

/// A question's cosines to its source's contrast questions: questions on
/// subjects the source does not mention, which it does not answer. Holds the
/// first [`MAX_CONTRAST_QUESTIONS`] finite cosines.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContrastCosines {
    values: [f32; MAX_CONTRAST_QUESTIONS],
    len: u8,
}

impl ContrastCosines {
    pub fn new(cosines: &[f32]) -> Self {
        let mut contrast = Self::default();
        for &cosine in cosines.iter().filter(|cosine| cosine.is_finite()) {
            let at = usize::from(contrast.len);
            if at == MAX_CONTRAST_QUESTIONS {
                break;
            }
            contrast.values[at] = cosine;
            contrast.len += 1;
        }
        contrast
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.values[..usize::from(self.len)]
    }
}

/// One answered question of a relevance sample: the memory it was generated
/// from, its dequantized vector and its cosines to that memory's contrast
/// questions.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledQuestion {
    pub source: MemoryId,
    pub vector: Vec<f32>,
    pub contrast: ContrastCosines,
}

impl SampledQuestion {
    pub fn new(source: MemoryId, vector: Vec<f32>, contrast: &[f32]) -> Self {
        Self {
            source,
            vector,
            contrast: ContrastCosines::new(contrast),
        }
    }
}

/// A question that matched the cue, the memory it recalls and its cosine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HypeHit {
    pub source: MemoryId,
    pub id: StatementId,
    pub score: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HypeAdmission {
    Admitted,
    NotWarm { warm_wanted: bool },
    NoCue,
    ModelMismatch,
    Busy,
}

/// Changes held while warming: at most the cap, beyond which the warm restarts.
enum Change {
    Replace(MemoryId, Vec<HypeRow>),
    Remove(MemoryId),
}

enum HypeSet {
    Cold,
    Warming {
        rows: HypeRows,
        pending: Vec<Change>,
        settle: WarmSettle,
    },
    Warm(HypeRows),
    OverCapacity,
    Retired,
}

struct HypeRows {
    width: StatementVectorWidth,
    cap: NonZeroUsize,
    model: Option<[u8; 16]>,
    values: Vec<i8>,
    scales: Vec<f32>,
    keys: Vec<(MemoryId, StatementId)>,
    contrast: Vec<ContrastCosines>,
    /// Each held source's contrast questions.
    contrast_vectors: HashMap<MemoryId, Vec<QuantizedVector>>,
}

impl HypeRows {
    fn new(width: StatementVectorWidth, cap: NonZeroUsize, reserved: usize) -> Self {
        let reserved = reserved.min(cap.get());
        Self {
            width,
            cap,
            model: None,
            values: Vec::with_capacity(reserved * usize::from(width.get())),
            scales: Vec::with_capacity(reserved),
            keys: Vec::with_capacity(reserved),
            contrast: Vec::with_capacity(reserved),
            contrast_vectors: HashMap::new(),
        }
    }

    /// Adds rows of the set's width and model; reports false at the cap.
    fn insert(&mut self, rows: Vec<HypeRow>) -> bool {
        let width = usize::from(self.width.get());
        for row in rows {
            if row.vector.values().len() != width
                || self.model.is_some_and(|model| model != row.model)
            {
                continue;
            }
            if self.keys.len() == self.cap.get() {
                return false;
            }
            self.keys.push((row.source, row.id));
            self.contrast.push(row.contrast);
            if !row.contrast_vectors.is_empty() {
                self.contrast_vectors
                    .entry(row.source)
                    .or_insert(row.contrast_vectors);
            }
            self.scales.push(row.vector.scale());
            self.values.extend_from_slice(row.vector.values());
            self.model = Some(row.model);
        }
        true
    }

    fn remove(&mut self, source: MemoryId) {
        self.contrast_vectors.remove(&source);
        let width = usize::from(self.width.get());
        let mut slot = self.keys.len();
        while slot > 0 {
            slot -= 1;
            if self.keys[slot].0 != source {
                continue;
            }
            let last = self.keys.len() - 1;
            self.keys.swap_remove(slot);
            self.contrast.swap_remove(slot);
            self.scales.swap_remove(slot);
            if slot != last {
                let end = last * width;
                self.values.copy_within(end..end + width, slot * width);
            }
            self.values.truncate(last * width);
        }
    }

    fn apply(&mut self, change: Change) -> bool {
        match change {
            Change::Replace(source, rows) => {
                self.remove(source);
                self.insert(rows)
            }
            Change::Remove(source) => {
                self.remove(source);
                true
            }
        }
    }

    fn bytes(&self) -> usize {
        self.values.capacity()
            + self.scales.capacity() * size_of::<f32>()
            + self.keys.capacity() * size_of::<(MemoryId, StatementId)>()
            + self.contrast.capacity() * size_of::<ContrastCosines>()
            + self.contrast_vectors.capacity() * size_of::<(MemoryId, Vec<QuantizedVector>)>()
            + self
                .contrast_vectors
                .values()
                .flat_map(|vectors| vectors.iter())
                .map(|vector| size_of::<QuantizedVector>() + vector.values().len())
                .sum::<usize>()
    }
}

pub struct ResidentHypeVectors {
    set: RwLock<HypeSet>,
}

impl ResidentHypeVectors {
    pub fn cold() -> Self {
        Self {
            set: RwLock::new(HypeSet::Cold),
        }
    }

    pub fn is_cold(&self) -> bool {
        matches!(*self.set.read(), HypeSet::Cold)
    }

    /// Waits for the set's lock while a change holds it; on an executor
    /// thread use [`Self::try_readiness`].
    pub fn readiness(&self) -> VectorSetReadiness {
        Self::readiness_of(&self.set.read())
    }

    /// `None` while a change holds the set.
    pub fn try_readiness(&self) -> Option<VectorSetReadiness> {
        self.set.try_read().map(|set| Self::readiness_of(&set))
    }

    fn readiness_of(set: &HypeSet) -> VectorSetReadiness {
        match set {
            HypeSet::Cold => VectorSetReadiness::Cold,
            HypeSet::Warming { settle, .. } => VectorSetReadiness::Warming(settle.wait()),
            HypeSet::Warm(_) | HypeSet::OverCapacity | HypeSet::Retired => {
                VectorSetReadiness::Settled
            }
        }
    }

    /// Starts warming a cold set expecting `stored` rows; a set with more
    /// stored rows than `cap` becomes `OverCapacity`. Reports whether warming
    /// started.
    pub fn begin_warm(&self, cap: NonZeroUsize, width: StatementVectorWidth, stored: u64) -> bool {
        let mut set = self.set.write();
        if !matches!(*set, HypeSet::Cold) {
            return false;
        }
        if stored > cap.get() as u64 {
            *set = HypeSet::OverCapacity;
            return false;
        }
        *set = HypeSet::Warming {
            rows: HypeRows::new(width, cap, stored as usize),
            pending: Vec::new(),
            settle: WarmSettle::new(),
        };
        true
    }

    /// Adds one page of stored rows to a warming set; reports whether the set
    /// is still warming.
    pub fn absorb(&self, rows: Vec<HypeRow>) -> bool {
        let mut set = self.set.write();
        let HypeSet::Warming { rows: resident, .. } = &mut *set else {
            return false;
        };
        if !resident.insert(rows) {
            *set = HypeSet::OverCapacity;
            return false;
        }
        true
    }

    /// Publishes a warming set after applying the changes held meanwhile.
    /// Returns the published row count.
    pub fn publish(&self) -> Option<usize> {
        let mut set = self.set.write();
        let HypeSet::Warming { .. } = &*set else {
            return None;
        };
        let HypeSet::Warming {
            mut rows, pending, ..
        } = std::mem::replace(&mut *set, HypeSet::Cold)
        else {
            unreachable!("hype set is warming under its write lock");
        };
        for change in pending {
            if !rows.apply(change) {
                *set = HypeSet::OverCapacity;
                return None;
            }
        }
        let count = rows.keys.len();
        *set = HypeSet::Warm(rows);
        Some(count)
    }

    /// Returns a warming set to cold so the next request warms it again.
    pub fn abandon_warm(&self) {
        let mut set = self.set.write();
        if matches!(*set, HypeSet::Warming { .. }) {
            *set = HypeSet::Cold;
        }
    }

    /// The source's questions are now exactly `rows`.
    pub fn replace_source(&self, source: MemoryId, rows: Vec<HypeRow>) {
        self.change(Change::Replace(source, rows));
    }

    /// The source was hard-forgotten: its questions stop scoring at once.
    pub fn remove_source(&self, source: MemoryId) {
        self.change(Change::Remove(source));
    }

    /// The generation retired: its rows are released and it never warms
    /// again.
    pub fn retire(&self) {
        let released = std::mem::replace(&mut *self.set.write(), HypeSet::Retired);
        drop(released);
    }

    fn change(&self, change: Change) {
        let mut set = self.set.write();
        match &mut *set {
            HypeSet::Warm(rows) => {
                if !rows.apply(change) {
                    *set = HypeSet::OverCapacity;
                }
            }
            HypeSet::Warming { rows, pending, .. } => {
                if pending.len() < rows.cap.get() {
                    pending.push(change);
                } else {
                    *set = HypeSet::Cold;
                }
            }
            HypeSet::Cold | HypeSet::OverCapacity | HypeSet::Retired => {}
        }
    }

    pub fn admission(&self, cue_model: Option<[u8; 16]>) -> HypeAdmission {
        let Some(cue_model) = cue_model else {
            return HypeAdmission::NoCue;
        };
        let Some(set) = self.set.try_read() else {
            return HypeAdmission::Busy;
        };
        match &*set {
            HypeSet::Cold => HypeAdmission::NotWarm { warm_wanted: true },
            HypeSet::Warm(rows) if !rows.keys.is_empty() => {
                if rows.model == Some(cue_model) {
                    HypeAdmission::Admitted
                } else {
                    HypeAdmission::ModelMismatch
                }
            }
            _ => HypeAdmission::NotWarm { warm_wanted: false },
        }
    }

    /// The `k` best questions by cosine that the cue matches more closely
    /// than it matches the centroid of every other memory's questions, best
    /// first, and the rows scanned.
    ///
    /// Questions share their interrogative form, so an unrelated question is
    /// already close to any question-shaped cue; the centroid of the other
    /// memories' questions measures that shared form for this cue, and only a
    /// question closer than it carries content the cue asks about. A memory
    /// whose questions are the only ones resident has no such baseline and is
    /// ranked by cosine alone.
    pub fn top_k(
        &self,
        cue: &QuantizedVector,
        cue_model: [u8; 16],
        k: usize,
    ) -> (Vec<HypeHit>, u64) {
        let set = self.set.read();
        let HypeSet::Warm(rows) = &*set else {
            return (Vec::new(), 0);
        };
        let width = usize::from(rows.width.get());
        if k == 0 || rows.model != Some(cue_model) || cue.values().len() != width {
            return (Vec::new(), 0);
        }
        let mut best = BinaryHeap::with_capacity(k.min(rows.keys.len()));
        let mut total = QuestionSum::new(width);
        for ((&(source, id), &scale), values) in rows
            .keys
            .iter()
            .zip(&rows.scales)
            .zip(rows.values.chunks_exact(width))
        {
            total.add(values, scale);
            let candidate = Scored(HypeHit {
                source,
                id,
                score: score(values, scale, cue),
            });
            if best.len() < k {
                best.push(candidate);
            } else if let Some(mut worst) = best.peek_mut() {
                if candidate < *worst {
                    *worst = candidate;
                }
            }
        }
        let hits: Vec<HypeHit> = best
            .into_sorted_vec()
            .into_iter()
            .map(|hit| hit.0)
            .collect();
        let mut own: HashMap<MemoryId, QuestionSum> = HashMap::with_capacity(hits.len());
        for hit in &hits {
            own.entry(hit.source)
                .or_insert_with(|| QuestionSum::new(width));
        }
        for ((source, &scale), values) in rows
            .keys
            .iter()
            .map(|(source, _)| source)
            .zip(&rows.scales)
            .zip(rows.values.chunks_exact(width))
        {
            if let Some(sum) = own.get_mut(source) {
                sum.add(values, scale);
            }
        }
        let scanned = rows.keys.len() as u64;
        drop(set);
        let admitted = hits
            .into_iter()
            .filter(|hit| {
                own.get(&hit.source)
                    .and_then(|own| total.without(own))
                    .is_none_or(|others| hit.score > others.cosine(cue))
            })
            .collect();
        (admitted, scanned)
    }

    /// At most `questions` answered questions of the warm set under
    /// `cue_model`, dequantized, each with the memory it was generated from
    /// and its cosines to that memory's contrast questions.
    /// Sources are taken whole and spread evenly over the set, so the sample
    /// holds questions that share a source as well as questions that do not.
    /// Selection follows source and question ids, never the order rows were
    /// warmed or replaced in, so every read of one stored state takes the same
    /// sample. Empty when the set is not warm under that model.
    pub fn sample(&self, cue_model: [u8; 16], questions: usize) -> Vec<SampledQuestion> {
        let set = self.set.read();
        let HypeSet::Warm(rows) = &*set else {
            return Vec::new();
        };
        if rows.model != Some(cue_model) || questions == 0 || rows.keys.is_empty() {
            return Vec::new();
        }
        let width = usize::from(rows.width.get());
        let mut by_source: Vec<(MemoryId, [u8; 16], usize)> = rows
            .keys
            .iter()
            .enumerate()
            .map(|(slot, (source, id))| (*source, id.to_bytes(), slot))
            .collect();
        by_source.sort_unstable();
        let sources = by_source
            .windows(2)
            .filter(|pair| pair[0].0 != pair[1].0)
            .count()
            + 1;
        let per_source = rows.keys.len().div_ceil(sources);
        let stride = (sources * per_source).div_ceil(questions).max(1);
        let mut sample = Vec::with_capacity(questions.min(rows.keys.len()));
        let mut source_at = 0;
        let mut previous = None;
        for &(source, _, slot) in &by_source {
            if previous != Some(source) {
                if previous.is_some() {
                    source_at += 1;
                }
                previous = Some(source);
            }
            if source_at % stride != 0 {
                continue;
            }
            if sample.len() == questions {
                break;
            }
            let scale = rows.scales[slot];
            let values = &rows.values[slot * width..(slot + 1) * width];
            sample.push(SampledQuestion {
                source,
                vector: values
                    .iter()
                    .map(|&value| f32::from(value) * scale)
                    .collect(),
                contrast: rows.contrast[slot],
            });
        }
        sample
    }

    /// The contrast questions of `source` in the warm set under `cue_model`;
    /// none when the set is not warm under it or the source has none.
    pub fn contrast_vectors(&self, cue_model: [u8; 16], source: MemoryId) -> Vec<QuantizedVector> {
        let set = self.set.read();
        let HypeSet::Warm(rows) = &*set else {
            return Vec::new();
        };
        if rows.model != Some(cue_model) {
            return Vec::new();
        }
        rows.contrast_vectors
            .get(&source)
            .cloned()
            .unwrap_or_default()
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        match &*self.set.read() {
            HypeSet::Warm(rows) | HypeSet::Warming { rows, .. } => rows.keys.len(),
            _ => 0,
        }
    }

    pub fn bytes(&self) -> usize {
        match &*self.set.read() {
            HypeSet::Warm(rows) | HypeSet::Warming { rows, .. } => rows.bytes(),
            _ => 0,
        }
    }
}

/// The dequantized sum of a set of question vectors and how many it holds.
struct QuestionSum {
    vector: Vec<f32>,
    count: usize,
}

impl QuestionSum {
    fn new(width: usize) -> Self {
        Self {
            vector: vec![0.0; width],
            count: 0,
        }
    }

    fn add(&mut self, values: &[i8], scale: f32) {
        for (sum, &value) in self.vector.iter_mut().zip(values) {
            *sum += f32::from(value) * scale;
        }
        self.count += 1;
    }

    /// This set minus `part`, a subset of it; `None` when nothing remains.
    fn without(&self, part: &Self) -> Option<Self> {
        (self.count > part.count).then(|| Self {
            vector: self
                .vector
                .iter()
                .zip(&part.vector)
                .map(|(whole, part)| whole - part)
                .collect(),
            count: self.count - part.count,
        })
    }

    /// The cosine between the cue and this set's centroid; zero when the
    /// vectors cancel out.
    fn cosine(&self, cue: &QuantizedVector) -> f32 {
        let mut dot = 0.0_f64;
        let mut squared = 0.0_f64;
        for (&sum, &value) in self.vector.iter().zip(cue.values()) {
            dot += f64::from(sum) * f64::from(value);
            squared += f64::from(sum).powi(2);
        }
        if squared == 0.0 {
            return 0.0;
        }
        (dot * f64::from(cue.scale()) / squared.sqrt()) as f32
    }
}

/// Orders better hits first: a higher score, then the lower id.
struct Scored(HypeHit);

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.id.to_bytes().cmp(&other.0.id.to_bytes()))
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Scored {}

#[cfg(test)]
mod tests {
    use super::super::warm_readiness::VectorWarmWait;
    use super::*;
    use crate::executor::statement_vector_codec::{quantize, reduce};
    use brain_core::VECTOR_DIM;

    const MODEL: [u8; 16] = [7; 16];

    fn width() -> StatementVectorWidth {
        StatementVectorWidth::new(64).unwrap()
    }

    fn axis(axis: usize) -> QuantizedVector {
        let mut full = [0.0; VECTOR_DIM];
        full[axis] = 1.0;
        quantize(&reduce(&full, width()).unwrap())
    }

    fn memory(n: u64) -> MemoryId {
        MemoryId::from_raw((5_u128 << 96) | u128::from(n))
    }

    fn row(source: u64, question: u8, at: usize) -> HypeRow {
        HypeRow::new(
            memory(source),
            StatementId::from_bytes([question; 16]),
            MODEL,
            axis(at),
        )
    }

    fn warm(set: &ResidentHypeVectors, rows: Vec<HypeRow>) {
        assert!(set.begin_warm(NonZeroUsize::new(8).unwrap(), width(), rows.len() as u64));
        assert!(set.absorb(rows));
        set.publish().unwrap();
    }

    #[test]
    fn the_closest_question_recalls_its_memory() {
        let set = ResidentHypeVectors::cold();
        warm(&set, vec![row(1, 1, 0), row(2, 2, 1)]);
        assert_eq!(set.admission(Some(MODEL)), HypeAdmission::Admitted);
        let (hits, scanned) = set.top_k(&axis(1), MODEL, 1);
        assert_eq!(scanned, 2);
        assert_eq!(hits[0].source, memory(2));
    }

    #[test]
    fn a_replaced_or_forgotten_source_keeps_only_its_current_questions() {
        let set = ResidentHypeVectors::cold();
        warm(&set, vec![row(1, 1, 0), row(1, 2, 1), row(2, 3, 2)]);
        set.replace_source(memory(1), vec![row(1, 4, 3)]);
        assert_eq!(set.len(), 2);
        let (hits, _) = set.top_k(&axis(3), MODEL, 1);
        assert_eq!(hits[0].id, StatementId::from_bytes([4; 16]));
        set.remove_source(memory(2));
        let (hits, _) = set.top_k(&axis(2), MODEL, 8);
        assert!(hits.iter().all(|hit| hit.source != memory(2)));
    }

    #[test]
    fn a_sampled_question_keeps_its_contrast_when_another_source_is_replaced_or_removed() {
        let set = ResidentHypeVectors::cold();
        let rows = (1..=3_u64)
            .map(|source| row(source, source as u8, 0).with_contrast(vec![axis(source as usize)]))
            .collect();
        warm(&set, rows);
        set.remove_source(memory(1));
        set.replace_source(
            memory(2),
            vec![row(2, 9, 1).with_contrast(vec![
                axis(1),
                axis(4),
                axis(5),
                axis(6),
                axis(7),
                axis(8),
            ])],
        );
        let contrast: Vec<(MemoryId, Vec<f32>)> = set
            .sample(MODEL, 8)
            .into_iter()
            .map(|question| (question.source, question.contrast.as_slice().to_vec()))
            .collect();
        assert_eq!(
            contrast,
            [
                (memory(2), vec![1.0, 0.0, 0.0, 0.0, 0.0]),
                (memory(3), vec![0.0])
            ]
        );
        assert!(set.contrast_vectors(MODEL, memory(1)).is_empty());
        assert_eq!(
            set.contrast_vectors(MODEL, memory(2)),
            [axis(1), axis(4), axis(5), axis(6), axis(7)]
        );
        assert_eq!(set.contrast_vectors(MODEL, memory(3)), [axis(3)]);
        assert!(set.contrast_vectors([8; 16], memory(3)).is_empty());
    }

    #[test]
    fn a_relevance_sample_takes_whole_sources_spread_over_the_set_whatever_the_warm_order() {
        let set = ResidentHypeVectors::cold();
        let rows: Vec<HypeRow> = (0..8_u64)
            .flat_map(|source| {
                (0..3_u8)
                    .map(move |question| row(source, source as u8 * 3 + question, question.into()))
            })
            .collect();
        assert!(set.begin_warm(NonZeroUsize::new(64).unwrap(), width(), rows.len() as u64));
        assert!(set.absorb(rows));
        set.publish().unwrap();

        let sample = set.sample(MODEL, 12);
        assert_eq!(sample.len(), 12);
        let mut sources: Vec<MemoryId> = sample.iter().map(|question| question.source).collect();
        sources.dedup();
        assert_eq!(sources, [memory(0), memory(2), memory(4), memory(6)]);
        for question in &sample {
            let norm: f32 = question.vector.iter().map(|value| value * value).sum();
            assert!((norm - 1.0).abs() < 0.02, "{norm}");
        }
        assert!(set.sample([8; 16], 12).is_empty());

        let reordered = ResidentHypeVectors::cold();
        let mut rows: Vec<HypeRow> = (0..8_u64)
            .flat_map(|source| {
                (0..3_u8)
                    .map(move |question| row(source, source as u8 * 3 + question, question.into()))
            })
            .collect();
        rows.reverse();
        assert!(reordered.begin_warm(NonZeroUsize::new(64).unwrap(), width(), rows.len() as u64));
        assert!(reordered.absorb(rows));
        reordered.publish().unwrap();
        assert_eq!(reordered.sample(MODEL, 12), sample);
        assert!(ResidentHypeVectors::cold().sample(MODEL, 12).is_empty());
    }

    #[test]
    fn changes_during_warming_apply_when_the_set_publishes() {
        let set = ResidentHypeVectors::cold();
        assert!(set.begin_warm(NonZeroUsize::new(8).unwrap(), width(), 1));
        set.remove_source(memory(1));
        assert!(set.absorb(vec![row(1, 1, 0)]));
        assert_eq!(set.publish(), Some(0));
    }

    #[test]
    fn a_hard_forgotten_source_yields_its_slot_to_a_weaker_match() {
        let set = ResidentHypeVectors::cold();
        let strong = axis(0);
        let weak = {
            let mut full = [0.0; VECTOR_DIM];
            full[0] = 0.6;
            full[1] = 0.8;
            quantize(&reduce(&full, width()).unwrap())
        };
        warm(
            &set,
            vec![
                HypeRow::new(memory(1), StatementId::from_bytes([1; 16]), MODEL, strong),
                HypeRow::new(memory(2), StatementId::from_bytes([2; 16]), MODEL, weak),
            ],
        );
        let (hits, _) = set.top_k(&axis(0), MODEL, 1);
        assert_eq!(hits[0].source, memory(1));
        set.remove_source(memory(1));
        let (hits, scanned) = set.top_k(&axis(0), MODEL, 1);
        assert_eq!(scanned, 1);
        assert_eq!(hits[0].source, memory(2));
    }

    #[test]
    fn a_retired_generation_releases_its_questions_and_never_warms_again() {
        let set = ResidentHypeVectors::cold();
        warm(&set, vec![row(1, 1, 0)]);
        set.retire();
        assert_eq!(set.len(), 0);
        assert_eq!(set.bytes(), 0);
        assert!(!set.is_cold());
        assert!(!set.begin_warm(NonZeroUsize::new(8).unwrap(), width(), 1));
        assert_eq!(
            set.admission(Some(MODEL)),
            HypeAdmission::NotWarm { warm_wanted: false }
        );
        assert!(set.top_k(&axis(0), MODEL, 1).0.is_empty());
    }

    /// A question-shaped vector: the form every question shares plus the
    /// content axis of what it asks.
    fn question(content: usize) -> QuantizedVector {
        let mut full = [0.0; VECTOR_DIM];
        full[0] = 0.7;
        full[content] = 0.71;
        quantize(&reduce(&full, width()).unwrap())
    }

    fn asked(source: u64, id: u8, content: usize) -> HypeRow {
        HypeRow::new(
            memory(source),
            StatementId::from_bytes([id; 16]),
            MODEL,
            question(content),
        )
    }

    #[test]
    fn a_cue_paraphrasing_one_stored_question_admits_only_that_memory() {
        let set = ResidentHypeVectors::cold();
        warm(
            &set,
            vec![
                asked(1, 1, 1),
                asked(1, 2, 2),
                asked(2, 3, 3),
                asked(3, 4, 4),
            ],
        );
        let (hits, scanned) = set.top_k(&question(3), MODEL, 8);
        assert_eq!(scanned, 4);
        assert_eq!(
            hits.iter().map(|hit| hit.source).collect::<Vec<_>>(),
            [memory(2)],
            "{hits:?}"
        );
    }

    #[test]
    fn an_unrelated_question_shaped_cue_promotes_no_memory() {
        let set = ResidentHypeVectors::cold();
        warm(&set, vec![asked(1, 1, 1), asked(2, 2, 2), asked(3, 3, 3)]);
        let cue = question(9);
        let (hits, _) = set.top_k(&cue, MODEL, 8);
        assert!(hits.is_empty(), "{hits:?}");
        assert!(
            score(question(1).values(), question(1).scale(), &cue) > 0.4,
            "the shared question form alone makes the cosine high"
        );
    }

    #[test]
    fn a_memory_whose_questions_are_the_only_ones_resident_ranks_by_cosine() {
        let set = ResidentHypeVectors::cold();
        warm(&set, vec![asked(1, 1, 1), asked(1, 2, 2)]);
        let (hits, _) = set.top_k(&question(9), MODEL, 8);
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert!(hits.iter().all(|hit| hit.source == memory(1)));
    }

    #[test]
    fn a_generation_above_the_cap_scores_nothing() {
        let set = ResidentHypeVectors::cold();
        assert!(!set.begin_warm(NonZeroUsize::new(1).unwrap(), width(), 2));
        assert_eq!(
            set.admission(Some(MODEL)),
            HypeAdmission::NotWarm { warm_wanted: false }
        );
    }

    fn warm_wait(set: &ResidentHypeVectors) -> VectorWarmWait {
        match set.readiness() {
            VectorSetReadiness::Warming(wait) => wait,
            VectorSetReadiness::Cold => panic!("the set is cold"),
            VectorSetReadiness::Settled => panic!("the set is settled"),
        }
    }

    #[test]
    fn a_reader_waiting_for_the_warm_proceeds_when_the_set_publishes_and_not_before() {
        let set = ResidentHypeVectors::cold();
        assert!(matches!(set.readiness(), VectorSetReadiness::Cold));
        assert!(set.begin_warm(NonZeroUsize::new(8).unwrap(), width(), 2));
        let mut first = Box::pin(warm_wait(&set).settled());
        let mut second = Box::pin(warm_wait(&set).settled());
        assert!(
            futures_lite::future::block_on(futures_lite::future::poll_once(&mut first)).is_none()
        );
        assert!(set.absorb(vec![row(1, 1, 0), row(2, 2, 1)]));
        assert!(
            futures_lite::future::block_on(futures_lite::future::poll_once(&mut first)).is_none()
        );
        set.publish().unwrap();
        futures_lite::future::block_on(first);
        futures_lite::future::block_on(second.as_mut());
        assert!(matches!(
            set.try_readiness(),
            Some(VectorSetReadiness::Settled)
        ));
        assert_eq!(set.admission(Some(MODEL)), HypeAdmission::Admitted);
    }

    #[test]
    fn a_warm_that_ends_without_publishing_releases_its_readers() {
        let cap = NonZeroUsize::new(1).unwrap();
        let abandoned = ResidentHypeVectors::cold();
        assert!(abandoned.begin_warm(cap, width(), 1));
        let wait = warm_wait(&abandoned);
        abandoned.abandon_warm();
        futures_lite::future::block_on(wait.settled());
        assert!(matches!(abandoned.readiness(), VectorSetReadiness::Cold));

        let over = ResidentHypeVectors::cold();
        assert!(over.begin_warm(cap, width(), 1));
        let wait = warm_wait(&over);
        assert!(!over.absorb(vec![row(1, 1, 0), row(2, 2, 1)]));
        futures_lite::future::block_on(wait.settled());
        assert!(matches!(over.readiness(), VectorSetReadiness::Settled));

        let retired = ResidentHypeVectors::cold();
        assert!(retired.begin_warm(cap, width(), 1));
        let wait = warm_wait(&retired);
        retired.retire();
        futures_lite::future::block_on(wait.settled());
        assert!(matches!(retired.readiness(), VectorSetReadiness::Settled));
    }
}
