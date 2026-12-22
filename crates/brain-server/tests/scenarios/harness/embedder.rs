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
//! that uses only synonyms of a memory's words still reaches it. The scenario
//! can make every embed fail, as an unreachable provider does.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use brain_embed::{Dispatcher, VECTOR_DIM};

/// The axis every text carries.
const SHARED_AXIS: usize = 0;
/// The weight of the shared axis against one content word.
const SHARED_WEIGHT: f32 = 1.0;
/// Synonym axes; hashed words use the axes above them.
const SYNONYM_AXES: usize = 32;
/// Every axis lies within the narrowest width Brain compares vectors at (the
/// statement-vector width), so a reduced vector keeps a text's whole meaning.
const MEANING_AXES: usize = 256;

/// Words that carry no meaning of their own.
const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "has",
    "her", "his", "he", "she", "it", "its", "in", "is", "of", "on", "or", "our", "the", "their",
    "they", "to", "was", "we", "what", "when", "where", "which", "who", "whom", "with", "how",
    "now", "s", "i", "my", "me", "you", "your",
];

pub struct MeaningEmbedder {
    synonyms: Vec<(&'static str, usize)>,
    words: Mutex<HashMap<String, usize>>,
    failing: AtomicBool,
    calls: AtomicUsize,
}

impl MeaningEmbedder {
    /// `synonyms` pairs a word prefix with its synonym axis, below
    /// [`SYNONYM_AXES`]; prefixes sharing an axis mean the same.
    pub fn new(synonyms: &[(&'static str, usize)]) -> Self {
        assert!(
            synonyms
                .iter()
                .all(|(_, axis)| (1..SYNONYM_AXES).contains(axis)),
            "synonym axes are 1..{SYNONYM_AXES}"
        );
        Self {
            synonyms: synonyms.to_vec(),
            words: Mutex::default(),
            failing: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        }
    }

    /// Whether every later embed fails as an unreachable provider does.
    pub fn set_failing(&self, failing: bool) {
        self.failing.store(failing, Ordering::SeqCst);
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
                    if next < MEANING_AXES {
                        words.insert(word.to_owned(), next);
                        return next;
                    }
                    let hash = word.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                    });
                    SYNONYM_AXES + (hash % (MEANING_AXES - SYNONYM_AXES) as u64) as usize
                },
                |(_, axis)| *axis,
            )
    }

    pub fn vector_of(&self, text: &str) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0f32; VECTOR_DIM];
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

    fn fingerprint(&self) -> [u8; 16] {
        [0x5C; 16]
    }
}
