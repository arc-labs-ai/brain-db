use crate::VECTOR_DIM;

/// How many leading lanes of an embedding vector are zero, from 0 to
/// [`VECTOR_DIM`]. A prefix of `n` lanes has a direction, and so can be
/// normalised and ranked, exactly when it is not covered: fewer than `n`
/// leading lanes are zero. A fact about the vector alone, independent of any
/// prefix width, so it may be stored beside the vector and judged later
/// against whatever width the reader ranks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeadingZeroLanes(u16);

impl LeadingZeroLanes {
    /// The leading zero lanes of `vector`; a negative zero is zero.
    pub fn of(vector: &[f32; VECTOR_DIM]) -> Self {
        let zeros = vector
            .iter()
            .position(|&lane| lane != 0.0)
            .unwrap_or(VECTOR_DIM);
        Self(u16::try_from(zeros).expect("VECTOR_DIM fits in u16"))
    }

    /// A stored count; refuses one above [`VECTOR_DIM`].
    pub fn from_stored(zeros: u16) -> Option<Self> {
        (usize::from(zeros) <= VECTOR_DIM).then_some(Self(zeros))
    }

    pub fn get(self) -> u16 {
        self.0
    }

    /// Whether every one of the first `lanes` lanes is zero.
    pub fn covers(self, lanes: u16) -> bool {
        self.0 >= lanes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leading_zero_lanes_count_up_to_the_first_nonzero_lane() {
        let mut vector = [0.0; VECTOR_DIM];
        assert_eq!(LeadingZeroLanes::of(&vector).get(), VECTOR_DIM as u16);
        vector[3] = -0.0;
        vector[7] = f32::from_bits(1);
        let zeros = LeadingZeroLanes::of(&vector);
        assert_eq!(zeros.get(), 7);
        assert!(zeros.covers(7));
        assert!(!zeros.covers(8));
    }

    #[test]
    fn a_stored_count_above_the_vector_width_is_refused() {
        assert!(LeadingZeroLanes::from_stored(VECTOR_DIM as u16).is_some());
        assert!(LeadingZeroLanes::from_stored(VECTOR_DIM as u16 + 1).is_none());
    }
}
