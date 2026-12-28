//! A deterministic embedder with graded similarity, standing in for a
//! meaning model.
//!
//! A text embeds as the normalised count vector of its content words: each
//! word owns one axis of its own, the first free one when the embedder first
//! meets it, and the words a scenario lists as synonyms share one axis.
//! Past the last free axis a word shares one by hash. Every text also carries one shared axis, as real
//! embedding spaces put every sentence in one cone, so no two texts are
//! orthogonal: an unrelated cue still has a nearest memory, at a low cosine.
//!
//! Two texts sharing more meaning words score a higher cosine; a paraphrase
//! that uses only synonyms of a memory's words still reaches it. A scenario
//! may instead embed the texts of [`MEASURED`] as a real model did: they take
//! the top axes of the meaning width, below which words are placed, so a
//! measured text and a counted one share no axis. The scenario can make every
//! embed fail, as an unreachable provider does.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use brain_embed::{Dispatcher, VECTOR_DIM};

use super::measured::MEASURED;

/// The axis every text carries.
const SHARED_AXIS: usize = 0;
/// The weight of the shared axis against one content word.
const SHARED_WEIGHT: f32 = 1.0;
/// Synonym axes; hashed words use the axes above them.
const SYNONYM_AXES: usize = 32;
/// Every axis lies within the narrowest width Brain compares vectors at (the
/// statement-vector width), so a reduced vector keeps a text's whole meaning.
const MEANING_AXES: usize = 256;
/// The first axis of the measured texts' vectors.
const MEASURED_AXES: usize = MEANING_AXES - MEASURED[0].1.len();

/// Words that carry no meaning of their own.
const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "has",
    "her", "his", "he", "she", "it", "its", "in", "is", "of", "on", "or", "our", "the", "their",
    "they", "to", "was", "we", "what", "when", "where", "which", "who", "whom", "with", "how",
    "now", "s", "i", "my", "me", "you", "your",
];

pub struct MeaningEmbedder {
    synonyms: Vec<(&'static str, usize)>,
    /// Word axes end here: below the measured texts' axes when they embed.
    word_axes: usize,
    words: Mutex<HashMap<String, usize>>,
    /// The measured texts embedded so far.
    measured: Mutex<BTreeSet<&'static str>>,
    failing: AtomicBool,
    calls: AtomicUsize,
}

impl MeaningEmbedder {
    /// `synonyms` pairs a word prefix with its synonym axis, below
    /// [`SYNONYM_AXES`]; prefixes sharing an axis mean the same.
    /// With `measured`, the texts of [`MEASURED`] embed as the model did.
    pub fn new(synonyms: &[(&'static str, usize)], measured: bool) -> Self {
        assert!(
            synonyms
                .iter()
                .all(|(_, axis)| (1..SYNONYM_AXES).contains(axis)),
            "synonym axes are 1..{SYNONYM_AXES}"
        );
        Self {
            synonyms: synonyms.to_vec(),
            word_axes: if measured {
                MEASURED_AXES
            } else {
                MEANING_AXES
            },
            words: Mutex::default(),
            measured: Mutex::default(),
            failing: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        }
    }

    /// Whether every later embed fails as an unreachable provider does.
    pub fn set_failing(&self, failing: bool) {
        self.failing.store(failing, Ordering::SeqCst);
    }

    /// The measured texts embedded so far.
    pub fn measured_texts(&self) -> BTreeSet<&'static str> {
        self.measured.lock().expect("measured texts").clone()
    }

    /// Embed calls made so far, failed ones included.
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn axis(&self, word: &str) -> usize {
        self.synonyms
            .iter()
            .find(|(prefix, _)| word.starts_with(prefix))
            .map_or_else(
                || {
                    let mut words = self.words.lock().expect("word axes");
                    let next = SYNONYM_AXES + words.len();
                    if let Some(axis) = words.get(word) {
                        return *axis;
                    }
                    if next < self.word_axes {
                        words.insert(word.to_owned(), next);
                        return next;
                    }
                    let hash = word.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                    });
                    SYNONYM_AXES + (hash % (self.word_axes - SYNONYM_AXES) as u64) as usize
                },
                |(_, axis)| *axis,
            )
    }

    pub fn vector_of(&self, text: &str) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0f32; VECTOR_DIM];
        if self.word_axes == MEASURED_AXES {
            if let Some((known, measured)) = MEASURED.iter().find(|(known, _)| *known == text) {
                self.measured.lock().expect("measured texts").insert(known);
                vector[MEASURED_AXES..MEANING_AXES].copy_from_slice(measured);
                let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
                vector.iter_mut().for_each(|x| *x /= norm);
                return vector;
            }
        }
        vector[SHARED_AXIS] = SHARED_WEIGHT;
        let lower = text.to_lowercase();
        for word in lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty() && !STOPWORDS.contains(word))
        {
            vector[self.axis(word)] += 1.0;
        }
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        vector.iter_mut().for_each(|x| *x /= norm);
        vector
    }

    fn answer(&self, texts: &[&str]) -> Result<Vec<[f32; VECTOR_DIM]>, brain_embed::EmbedError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.failing.load(Ordering::SeqCst) {
            return Err(brain_embed::EmbedError::ProviderTransport {
                provider: "scenario-meaning",
                detail: "the scenario's embedder is down".into(),
            });
        }
        Ok(texts.iter().map(|text| self.vector_of(text)).collect())
    }
}

impl Dispatcher for MeaningEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { self.answer(&[text]).map(|mut vectors| vectors.remove(0)) })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { self.answer(texts) })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn cached_query(&self, text: &str) -> Option<[f32; VECTOR_DIM]> {
        (!self.failing.load(Ordering::SeqCst)).then(|| self.vector_of(text))
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0x5C; 16]
    }
}
