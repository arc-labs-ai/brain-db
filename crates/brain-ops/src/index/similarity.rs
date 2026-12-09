//! Cosine scoring of stored vectors, and the per-thread timer that
//! attributes scoring time separately from frame retrieval.

use std::cell::Cell;

use brain_core::VECTOR_DIM;

thread_local! {
    static FRAME_SCORE_NANOS: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Attribute the shared cosine arithmetic separately from frame retrieval.
/// The scope restores its caller's timing state even when a frame read fails.
pub struct FrameScoreTimer {
    previous: Option<u64>,
}

impl FrameScoreTimer {
    pub fn start() -> Self {
        Self {
            previous: FRAME_SCORE_NANOS.with(|nanos| nanos.replace(Some(0))),
        }
    }

    pub fn nanos(&self) -> u64 {
        FRAME_SCORE_NANOS.with(|nanos| nanos.get().unwrap_or(0))
    }
}

impl Drop for FrameScoreTimer {
    fn drop(&mut self) {
        FRAME_SCORE_NANOS.with(|nanos| nanos.set(self.previous));
    }
}

/// Cosine similarity between the query (with precomputed norm `a_norm`)
/// and candidate `b`, SIMD-accelerated over 8-wide lanes. Returns 0.0 when
/// either vector has zero magnitude (degenerate — never a real match).
pub fn cosine_prenorm(a: &[f32; VECTOR_DIM], a_norm: f32, b: &[f32; VECTOR_DIM]) -> f32 {
    use wide::f32x8;
    let score_started =
        FRAME_SCORE_NANOS.with(|nanos| nanos.get().map(|_| std::time::Instant::now()));
    let mut dot = f32x8::ZERO;
    let mut bsq = f32x8::ZERO;
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
        let va = f32x8::from([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let vb = f32x8::from([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        dot += va * vb;
        bsq += vb * vb;
    }
    let b_norm = bsq.reduce_add().sqrt();
    let denom = a_norm * b_norm;
    let score = if denom <= f32::EPSILON {
        0.0
    } else {
        dot.reduce_add() / denom
    };
    if let Some(started) = score_started {
        let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        FRAME_SCORE_NANOS.with(|nanos| {
            nanos.set(nanos.get().map(|total| total.saturating_add(elapsed)));
        });
    }
    score
}
