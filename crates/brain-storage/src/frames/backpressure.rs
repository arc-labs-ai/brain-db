//! Admission limits for durable rows that a space's index has not covered.

use super::{Tip, ROW_ID_BYTES, VECTOR_BYTES};

/// What a space may hold unindexed before writes are refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailBound {
    /// Unindexed row count at which writes are refused.
    pub max_rows: u64,
    /// Unindexed byte count at which writes are refused.
    pub max_bytes: u64,
}

impl Default for TailBound {
    /// 10,000 rows or 64 MiB, whichever binds first.
    fn default() -> Self {
        Self {
            max_rows: 10_000,
            max_bytes: 67_108_864,
        }
    }
}

/// How far behind a space's index is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    /// Durable rows not covered by the index.
    pub rows: u64,
    /// Bytes attributed to those rows, saturated at `u64::MAX`.
    pub bytes: u64,
}

/// What the tail says about admitting a write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// Admit with the headroom remaining before either bound binds.
    Admit {
        /// Additional rows until the row bound binds.
        rows_left: u64,
        /// Additional bytes until the byte bound binds.
        bytes_left: u64,
    },
    /// Refuse because scanning the unindexed tail has reached a bound.
    Refuse(TailPressure),
}

/// The bound that refuses a write; rows take precedence when both bind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TailPressure {
    /// The unindexed row count has reached its bound.
    #[error("unindexed tail holds {held} rows; row bound is {max}")]
    Rows {
        /// Rows held in the tail.
        held: u64,
        /// Row count at which writes are refused.
        max: u64,
    },
    /// The unindexed byte count has reached its bound.
    #[error("unindexed tail holds {held} bytes; byte bound is {max}")]
    Bytes {
        /// Bytes attributed to the tail.
        held: u64,
        /// Byte count at which writes are refused.
        max: u64,
    },
}

/// The tail between what a space holds and what its index covered.
///
/// Segments append in arrival order. If either covered counter is ahead of
/// the space's counter, the whole rebuilt or restored space is the tail.
/// Byte counts saturate at `u64::MAX`, so overflow cannot admit a write.
/// Each row accounts for its row id and vector from the frame format.
#[must_use]
pub fn tail(space: Tip, covered: Tip) -> Tail {
    let rows = if covered.frames > space.frames || covered.rows > space.rows {
        space.rows
    } else {
        space.rows.saturating_sub(covered.rows)
    };
    let bytes_per_row = (ROW_ID_BYTES as u64).saturating_add(VECTOR_BYTES as u64);
    Tail {
        rows,
        bytes: rows.saturating_mul(bytes_per_row),
    }
}

/// Admit only while both tail counts are strictly below their bounds.
///
/// Rows name the refusal when both bounds bind. A zero bound refuses even
/// an empty tail.
#[must_use]
pub fn admit(tail: Tail, bound: TailBound) -> Admission {
    if tail.rows >= bound.max_rows {
        Admission::Refuse(TailPressure::Rows {
            held: tail.rows,
            max: bound.max_rows,
        })
    } else if tail.bytes >= bound.max_bytes {
        Admission::Refuse(TailPressure::Bytes {
            held: tail.bytes,
            max: bound.max_bytes,
        })
    } else {
        Admission::Admit {
            rows_left: bound.max_rows.saturating_sub(tail.rows),
            bytes_left: bound.max_bytes.saturating_sub(tail.bytes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        admit, tail, Admission, Tail, TailBound, TailPressure, Tip, ROW_ID_BYTES, VECTOR_BYTES,
    };

    #[test]
    fn default_bound_limits_rows_and_bytes() {
        assert_eq!(
            TailBound::default(),
            TailBound {
                max_rows: 10_000,
                max_bytes: 67_108_864,
            }
        );
    }

    #[test]
    fn equal_tips_have_no_tail_and_full_headroom() {
        let bound = TailBound::default();
        for tip in [
            Tip::empty(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 25,
            },
        ] {
            let held = tail(tip, tip);
            assert_eq!(held, Tail { rows: 0, bytes: 0 });
            assert_eq!(
                admit(held, bound),
                Admission::Admit {
                    rows_left: 10_000,
                    bytes_left: 67_108_864,
                }
            );
        }
    }

    #[test]
    fn one_row_accounts_for_the_frame_row_id_and_vector_widths() {
        assert_eq!(
            tail(
                Tip {
                    sequence: 0,
                    frames: 1,
                    rows: 1
                },
                Tip::empty()
            ),
            Tail {
                rows: 1,
                bytes: u64::try_from(ROW_ID_BYTES.saturating_add(VECTOR_BYTES)).unwrap(),
            },
        );
    }

    #[test]
    fn space_ahead_by_ten_rows_has_exact_tail_bytes() {
        assert_eq!(
            tail(
                Tip {
                    sequence: 0,
                    frames: 4,
                    rows: 35
                },
                Tip {
                    sequence: 0,
                    frames: 3,
                    rows: 25
                },
            ),
            Tail {
                rows: 10,
                bytes: 10_u64.saturating_mul(
                    u64::try_from(ROW_ID_BYTES.saturating_add(VECTOR_BYTES)).unwrap(),
                ),
            }
        );
    }

    #[test]
    fn covered_frames_ahead_make_the_whole_space_the_tail() {
        assert_eq!(
            tail(
                Tip {
                    sequence: 0,
                    frames: 3,
                    rows: 25
                },
                Tip {
                    sequence: 0,
                    frames: 4,
                    rows: 20
                },
            ),
            Tail {
                rows: 25,
                bytes: 25_u64.saturating_mul(
                    u64::try_from(ROW_ID_BYTES.saturating_add(VECTOR_BYTES)).unwrap(),
                ),
            }
        );
    }

    #[test]
    fn covered_rows_ahead_make_the_whole_space_the_tail() {
        assert_eq!(
            tail(
                Tip {
                    sequence: 0,
                    frames: 3,
                    rows: 25
                },
                Tip {
                    sequence: 0,
                    frames: 2,
                    rows: 30
                },
            ),
            Tail {
                rows: 25,
                bytes: 25_u64.saturating_mul(
                    u64::try_from(ROW_ID_BYTES.saturating_add(VECTOR_BYTES)).unwrap(),
                ),
            }
        );
    }

    #[test]
    fn row_bound_refuses_at_and_above_the_limit() {
        let bound = TailBound {
            max_rows: 10,
            max_bytes: 100,
        };
        assert_eq!(
            admit(Tail { rows: 9, bytes: 90 }, bound),
            Admission::Admit {
                rows_left: 1,
                bytes_left: 10,
            }
        );
        for rows in [10, 11] {
            assert_eq!(
                admit(Tail { rows, bytes: 90 }, bound),
                Admission::Refuse(TailPressure::Rows {
                    held: rows,
                    max: 10,
                })
            );
        }
    }

    #[test]
    fn byte_bound_refuses_at_and_above_the_limit() {
        let bound = TailBound {
            max_rows: 10,
            max_bytes: 100,
        };
        assert_eq!(
            admit(Tail { rows: 1, bytes: 99 }, bound),
            Admission::Admit {
                rows_left: 9,
                bytes_left: 1,
            }
        );
        for bytes in [100, 101] {
            assert_eq!(
                admit(Tail { rows: 1, bytes }, bound),
                Admission::Refuse(TailPressure::Bytes {
                    held: bytes,
                    max: 100,
                })
            );
        }
    }

    #[test]
    fn rows_name_the_refusal_when_both_bounds_bind() {
        assert_eq!(
            admit(
                Tail {
                    rows: 10,
                    bytes: 100
                },
                TailBound {
                    max_rows: 10,
                    max_bytes: 100,
                },
            ),
            Admission::Refuse(TailPressure::Rows { held: 10, max: 10 })
        );
    }

    #[test]
    fn frame_row_width_reaches_the_byte_bound() {
        let bytes_per_row = u64::try_from(ROW_ID_BYTES.saturating_add(VECTOR_BYTES)).unwrap();
        let bound = TailBound {
            max_rows: 10,
            max_bytes: bytes_per_row.saturating_mul(2),
        };
        assert_eq!(
            admit(
                tail(
                    Tip {
                        sequence: 0,
                        frames: 1,
                        rows: 1
                    },
                    Tip::empty()
                ),
                bound
            ),
            Admission::Admit {
                rows_left: 9,
                bytes_left: bytes_per_row,
            },
        );
        let held = tail(
            Tip {
                sequence: 0,
                frames: 1,
                rows: 2,
            },
            Tip::empty(),
        );
        assert_eq!(
            held,
            Tail {
                rows: 2,
                bytes: bound.max_bytes
            }
        );
        assert_eq!(
            admit(held, bound),
            Admission::Refuse(TailPressure::Bytes {
                held: bound.max_bytes,
                max: bound.max_bytes,
            }),
        );
    }

    #[test]
    fn zero_bounds_refuse_empty_and_nonempty_tails() {
        let bound = TailBound {
            max_rows: 0,
            max_bytes: 0,
        };
        for held in [Tail { rows: 0, bytes: 0 }, Tail { rows: 1, bytes: 1 }] {
            assert_eq!(
                admit(held, bound),
                Admission::Refuse(TailPressure::Rows {
                    held: held.rows,
                    max: 0,
                })
            );
        }
        assert_eq!(
            admit(
                Tail { rows: 0, bytes: 0 },
                TailBound {
                    max_rows: 10,
                    max_bytes: 0,
                },
            ),
            Admission::Refuse(TailPressure::Bytes { held: 0, max: 0 })
        );
    }

    #[test]
    fn overflowing_byte_count_saturates_and_refuses() {
        let rows = u64::MAX.saturating_sub(1);
        let held = tail(
            Tip {
                sequence: 0,
                frames: u64::MAX,
                rows,
            },
            Tip::empty(),
        );
        assert_eq!(
            held,
            Tail {
                rows,
                bytes: u64::MAX,
            }
        );
        assert_eq!(
            admit(
                held,
                TailBound {
                    max_rows: u64::MAX,
                    max_bytes: u64::MAX,
                },
            ),
            Admission::Refuse(TailPressure::Bytes {
                held: u64::MAX,
                max: u64::MAX,
            })
        );
    }
}
