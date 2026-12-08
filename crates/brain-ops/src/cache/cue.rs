//! Model binding for caller-supplied cue vectors.
//!
//! The vector cache lives in `brain_embed::CueCache`, which owns its byte
//! budget, eviction, and a key over namespace, credential, model fingerprint,
//! retrieval role and text.
//! This module holds only the model binding for the index being queried. It
//! borrows vectors without storing them or retaining cue text. Callers must
//! supply the fingerprint of the dispatcher that produced each vector.

use brain_core::VECTOR_DIM;
use thiserror::Error;

/// The model whose vector space a cue or index belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelFingerprint([u8; 16]);

impl ModelFingerprint {
    #[must_use]
    pub const fn new(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn bytes(self) -> [u8; 16] {
        self.0
    }
}

/// A cue whose producing model matches the requested index's model binding.
#[derive(Debug)]
pub struct BoundCue<'a> {
    vector: &'a [f32; VECTOR_DIM],
}

impl<'a> BoundCue<'a> {
    #[must_use]
    pub const fn vector(&self) -> &'a [f32; VECTOR_DIM] {
        self.vector
    }
}

/// Refusals that prevent cues and indexed rows from crossing vector spaces.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum CueError {
    #[error("cue model {found:?} does not match index model {expected:?}")]
    ModelMismatch {
        expected: ModelFingerprint,
        found: ModelFingerprint,
    },
}

/// An immutable model binding; cue vectors remain owned by the caller.
pub struct CueMemo {
    fingerprint: ModelFingerprint,
}

impl CueMemo {
    #[must_use]
    pub const fn new(fingerprint: ModelFingerprint) -> Self {
        Self { fingerprint }
    }

    #[must_use]
    pub const fn fingerprint(&self) -> ModelFingerprint {
        self.fingerprint
    }

    /// Borrows a cue only when its producing model matches the index binding.
    /// Fingerprint equality attests the caller's model label, not vector bytes.
    pub fn bind<'a>(
        &self,
        fingerprint: ModelFingerprint,
        vector: &'a [f32; VECTOR_DIM],
    ) -> Result<BoundCue<'a>, CueError> {
        if fingerprint != self.fingerprint {
            return Err(CueError::ModelMismatch {
                expected: self.fingerprint,
                found: fingerprint,
            });
        }
        Ok(BoundCue { vector })
    }
}

#[cfg(test)]
mod tests {
    use super::{CueError, CueMemo, ModelFingerprint};
    use brain_core::VECTOR_DIM;

    const MODEL: ModelFingerprint = ModelFingerprint::new([1; 16]);
    const OTHER_MODEL: ModelFingerprint = ModelFingerprint::new([2; 16]);

    #[test]
    fn binding_preserves_the_model_identity() {
        let memo = CueMemo::new(MODEL);
        assert_eq!(memo.fingerprint(), MODEL);
        assert_eq!(memo.fingerprint().bytes(), [1; 16]);
    }

    #[test]
    fn matching_model_borrows_every_lane_without_copying_the_vector() {
        let vector = std::array::from_fn(|lane| lane as f32 * 0.25 - 128.0);
        let memo = CueMemo::new(MODEL);
        let cue = memo.bind(MODEL, &vector).unwrap();
        assert_eq!(cue.vector(), &vector);
        assert!(std::ptr::eq(cue.vector(), &vector));
    }

    #[test]
    fn another_model_is_refused_with_both_fingerprints() {
        let memo = CueMemo::new(MODEL);
        let vector = [3.0; VECTOR_DIM];
        assert_eq!(
            memo.bind(OTHER_MODEL, &vector).unwrap_err(),
            CueError::ModelMismatch {
                expected: MODEL,
                found: OTHER_MODEL
            },
        );
        assert_eq!(memo.fingerprint(), MODEL);
        assert_eq!(memo.bind(MODEL, &vector).unwrap().vector(), &vector);
    }

    #[test]
    fn binding_never_substitutes_a_previously_seen_vector() {
        let memo = CueMemo::new(MODEL);
        let first = [3.0; VECTOR_DIM];
        let second = [7.0; VECTOR_DIM];
        let first_cue = memo.bind(MODEL, &first).unwrap();
        let second_cue = memo.bind(MODEL, &second).unwrap();
        assert_eq!(first_cue.vector(), &first);
        assert_eq!(second_cue.vector(), &second);
        assert!(std::ptr::eq(second_cue.vector(), &second));
    }
}
