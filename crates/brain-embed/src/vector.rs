//! The stored vector's width, and the normalisation every vector passes
//! through before it is stored or compared.
//!
//! Brain stores unit-length vectors of exactly [`VECTOR_DIM`] lanes. Cosine
//! similarity is then the dot product, so the index computes no norms and
//! divides by nothing, and `ENCODE_VECTOR_DIRECT` can refuse a submitted
//! vector by measuring its norm.

/// Lanes every stored vector carries, from [`brain_core::VECTOR_DIM`].
pub const VECTOR_DIM: usize = brain_core::VECTOR_DIM;

/// Norm below which a vector counts as pathological and the normaliser
/// refuses to divide.
const ZERO_NORM_EPS: f32 = 1e-8;

/// L2-normalise in place and return the norm the vector had **before**
/// normalisation, so the caller decides whether to refuse it.
///
/// A vector whose norm is below `1e-8` is left exactly as it was and its
/// small norm returned: there is no unit direction to scale it onto, and a
/// caller that does not check the returned norm must not be handed a vector
/// of infinities.
pub fn l2_normalize_in_place(v: &mut [f32; VECTOR_DIM]) -> f32 {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm < ZERO_NORM_EPS {
        return norm;
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalise_unit_vector_unchanged() {
        let mut v = [0.0f32; VECTOR_DIM];
        v[0] = 1.0;
        let n = l2_normalize_in_place(&mut v);
        assert!((n - 1.0).abs() < 1e-6);
        assert!((v[0] - 1.0).abs() < 1e-6);
        for x in &v[1..] {
            assert_eq!(*x, 0.0);
        }
    }

    #[test]
    fn normalise_norm_two_to_unit() {
        let mut v = [0.0f32; VECTOR_DIM];
        v[0] = 2.0;
        let n = l2_normalize_in_place(&mut v);
        assert!((n - 2.0).abs() < 1e-6);
        // After normalisation: v[0] == 1.0.
        assert!((v[0] - 1.0).abs() < 1e-6);

        let post_norm_sq: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((post_norm_sq - 1.0).abs() < 1e-6);
    }

    #[test]
    fn normalise_arbitrary_vector_becomes_unit() {
        // Pseudo-random but deterministic.
        let mut v = [0.0f32; VECTOR_DIM];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = ((i as f32 * 0.731).sin() + 0.1) * ((i as f32).cos() + 1.5);
        }
        let n = l2_normalize_in_place(&mut v);
        assert!(n > 0.0);
        let post: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((post - 1.0).abs() < 1e-5, "post-norm = {post}");
    }

    #[test]
    fn normalise_zero_vector_left_alone() {
        let mut v = [0.0f32; VECTOR_DIM];
        let n = l2_normalize_in_place(&mut v);
        assert!(n < ZERO_NORM_EPS);
        assert!(v.iter().all(|x| *x == 0.0), "zero vector must stay zero");
    }

    #[test]
    fn normalise_near_zero_vector_left_alone() {
        let mut v = [0.0f32; VECTOR_DIM];
        v[0] = 1e-12; // below the eps
        let n = l2_normalize_in_place(&mut v);
        assert!(n < ZERO_NORM_EPS);
        assert_eq!(v[0], 1e-12, "near-zero contents must be untouched");
    }
}
