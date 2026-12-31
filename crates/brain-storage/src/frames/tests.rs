use super::*;

fn vector(seed: f32) -> [f32; VECTOR_DIM] {
    let mut v = [0f32; VECTOR_DIM];
    for (index, lane) in v.iter_mut().enumerate() {
        // Distinct per seed AND per lane, so a scorer that reads the wrong
        // row or the wrong offset produces a different number.
        *lane = (seed + index as f32) * 0.001;
    }
    v
}

fn dot(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[test]
fn a_body_round_trips_every_row_in_stored_order() {
    let rows = vec![(7u128, vector(1.0)), (3u128, vector(2.0)), (99u128, vector(3.0))];
    let body = encode_body(&rows).expect("encode");
    assert_eq!(body.len(), body_bytes(3));

    let back = decode_body(&body).expect("decode");
    assert_eq!(back.len(), 3);
    for (expected, actual) in rows.iter().zip(back.iter()) {
        assert_eq!(expected.0, actual.0, "row id moved");
        assert_eq!(expected.1, actual.1, "vector changed");
    }
}

#[test]
fn row_ids_come_back_without_decoding_the_vectors() {
    let rows = vec![(42u128, vector(1.0)), (1u128, vector(2.0))];
    let body = encode_body(&rows).expect("encode");
    assert_eq!(row_ids(&body).expect("ids"), vec![42, 1]);
}

#[test]
fn an_empty_body_is_a_valid_body() {
    let body = encode_body(&[]).expect("encode");
    assert_eq!(body.len(), body_bytes(0));
    assert!(row_ids(&body).expect("ids").is_empty());
    assert!(decode_body(&body).expect("decode").is_empty());
    assert!(score_body(&body, &vector(1.0)).expect("score").is_empty());
}

#[test]
fn a_row_id_above_u64_max_round_trips_all_sixteen_little_endian_bytes() {
    let id = 0x1020_3040_5060_7080_90a0_b0c0_d0e0_f001u128;
    let rows = [(id, [2.0; VECTOR_DIM])];
    let body = encode_body(&rows).unwrap();

    assert!(id > u128::from(u64::MAX));
    assert_eq!(ROW_ID_BYTES, 16);
    assert_eq!(&body[2..18], &id.to_le_bytes());
    assert_eq!(row_ids(&body).unwrap(), vec![id]);
    assert_eq!(decode_body(&body).unwrap(), rows.to_vec());
    assert_eq!(score_body(&body, &[0.5; VECTOR_DIM]).unwrap(), vec![(id, 1024.0)]);
}

#[test]
fn ids_differing_only_above_bit_64_remain_distinct_after_round_trip() {
    let first = 1u128;
    let second = first | (1u128 << 64);
    let vector = [3.0; VECTOR_DIM];
    let first_body = encode_body(&[(first, vector)]).unwrap();
    let second_body = encode_body(&[(second, vector)]).unwrap();

    assert_eq!(first as u64, second as u64);
    assert_ne!(first_body, second_body);
    let first_ids = row_ids(&first_body).unwrap();
    let second_ids = row_ids(&second_body).unwrap();
    assert_eq!(first_ids, vec![first]);
    assert_eq!(second_ids, vec![second]);
    assert_ne!(first_ids, second_ids);
    let first_rows = decode_body(&first_body).unwrap();
    let second_rows = decode_body(&second_body).unwrap();
    assert_eq!(first_rows, vec![(first, vector)]);
    assert_eq!(second_rows, vec![(second, vector)]);
    assert_ne!(first_rows[0].0, second_rows[0].0);

    let body = encode_body(&[(first, vector), (second, vector)]).unwrap();
    assert_eq!(row_ids(&body).unwrap(), vec![first, second]);
    assert_eq!(decode_body(&body).unwrap(), vec![(first, vector), (second, vector)]);
    assert_eq!(
        score_body(&body, &[1.0; VECTOR_DIM]).unwrap(),
        vec![(first, 3072.0), (second, 3072.0)],
    );
}

#[test]
#[cfg_attr(miri, ignore = "Exercises a full 256-row frame using safe code.")]
fn body_size_matches_encoded_lengths_for_empty_single_and_full_frames() {
    for count in [0, 1, FRAME_MAX_ROWS] {
        let rows: Vec<_> = (0..count)
            .map(|index| (index as u128, vector(index as f32)))
            .collect();
        let body = encode_body(&rows).unwrap();
        let needed = 2usize.saturating_add(count.saturating_mul(16usize.saturating_add(4096)));
        assert_eq!(body_bytes(count), needed);
        assert_eq!(body.len(), needed);
        assert_eq!(decode_body(&body).unwrap(), rows);
    }
    assert_eq!(body_bytes(usize::MAX), usize::MAX);
}

#[test]
fn score_body_agrees_with_a_dot_product_per_row() {
    let rows = vec![(5u128, vector(1.0)), (6u128, vector(7.0)), (8u128, vector(0.5))];
    let body = encode_body(&rows).expect("encode");
    let query = vector(3.0);

    let scored = score_body(&body, &query).expect("score");
    assert_eq!(scored.len(), 3);
    for ((id, got), (expected_id, v)) in scored.iter().zip(rows.iter()) {
        assert_eq!(id, expected_id, "score attributed to the wrong row");
        let want = dot(v, &query);
        assert!(
            (got - want).abs() <= want.abs() * 1e-5 + 1e-6,
            "row {id}: scored {got}, dot product {want}"
        );
    }
}

#[test]
fn score_body_reads_the_same_bytes_decode_body_does() {
    let rows: Vec<(u128, [f32; VECTOR_DIM])> =
        (0..16u128).map(|i| (i * 11, vector(i as f32))).collect();
    let body = encode_body(&rows).expect("encode");
    let query = vector(2.5);

    let scored = score_body(&body, &query).expect("score");
    let decoded = decode_body(&body).expect("decode");
    assert_eq!(scored.len(), decoded.len());
    for ((sid, got), (did, v)) in scored.iter().zip(decoded.iter()) {
        assert_eq!(sid, did);
        let want = dot(v, &query);
        assert!((got - want).abs() <= want.abs() * 1e-5 + 1e-6);
    }
}

#[test]
#[cfg_attr(miri, ignore = "Exercises a full 256-row frame using safe code.")]
fn a_full_frame_is_accepted_and_one_row_more_is_refused() {
    let full: Vec<(u128, [f32; VECTOR_DIM])> = (0..FRAME_MAX_ROWS as u128)
        .map(|i| (i, vector(i as f32)))
        .collect();
    assert_eq!(decode_body(&encode_body(&full).unwrap()).unwrap(), full);

    let mut over = full;
    over.push((9999, vector(1.0)));
    assert_eq!(
        encode_body(&over),
        Err(FrameError::TooManyRows(FRAME_MAX_ROWS + 1))
    );
}

#[test]
fn a_body_cut_short_of_its_own_row_count_is_refused() {
    let rows = vec![(1u128, vector(1.0)), (2u128, vector(2.0))];
    let body = encode_body(&rows).expect("encode");
    let truncated = &body[..body.len() - 1];

    match decode_body(truncated) {
        Err(FrameError::Truncated { found, rows, needed }) => {
            assert_eq!(found, body.len() - 1);
            assert_eq!(rows, 2);
            assert_eq!(needed, body_bytes(2));
        }
        other => panic!("a truncated body must be refused, got {other:?}"),
    }
}

#[test]
fn a_body_with_no_row_count_is_refused() {
    assert_eq!(decode_body(&[]), Err(FrameError::NoHeader(0)));
    assert_eq!(decode_body(&[0u8]), Err(FrameError::NoHeader(1)));
}

#[test]
fn frames_append_and_read_back_in_order() {
    let mut segment = Vec::new();
    let first = [1u8; FRAME_NONCE_BYTES];
    let second = [2u8; FRAME_NONCE_BYTES];
    append_frame(&mut segment, &first, b"sealed-one").unwrap();
    append_frame(&mut segment, &second, b"sealed-two-longer").unwrap();

    let one = read_frame(&segment, 0).expect("first frame");
    assert_eq!(one.nonce, first);
    assert_eq!(one.sealed, b"sealed-one");

    let two = read_frame(&segment, one.next).expect("second frame");
    assert_eq!(two.nonce, second);
    assert_eq!(two.sealed, b"sealed-two-longer");
    assert_eq!(two.next, segment.len(), "the second frame ends the segment");
}

#[test]
fn a_segment_ending_inside_a_frame_is_refused() {
    let mut segment = Vec::new();
    append_frame(&mut segment, &[3u8; FRAME_NONCE_BYTES], b"sealed-body").unwrap();
    segment.truncate(segment.len() - 3);

    match read_frame(&segment, 0) {
        Err(FrameError::FramingTruncated {
            offset,
            claimed,
            available,
        }) => {
            assert_eq!(offset, 0);
            assert_eq!(claimed, b"sealed-body".len());
            assert_eq!(available, claimed - 3);
        }
        other => panic!("a cut-short segment must be refused, got {other:?}"),
    }
}

#[test]
fn a_segment_too_short_for_the_framing_is_refused() {
    assert!(read_frame(&[], 0).is_err());
    assert!(read_frame(&[0u8; FRAME_NONCE_BYTES], 0).is_err());
}

#[test]
fn a_tip_round_trips_and_an_append_advances_both_counters() {
    let empty = Tip::empty();
    assert!(empty.is_empty());
    assert_eq!(Tip::from_bytes(empty.to_bytes()), empty);

    let active = Tip {
        sequence: 7,
        ..empty
    };
    let one = active.appended(256);
    assert_eq!(one.sequence, 7);
    assert_eq!(one.frames, 1);
    assert_eq!(one.rows, 256);
    assert!(!one.is_empty());

    let two = one.appended(4);
    assert_eq!(two.sequence, 7);
    assert_eq!(two.frames, 2);
    assert_eq!(two.rows, 260);
    assert_eq!(Tip::from_bytes(two.to_bytes()), two);
}

#[test]
fn a_tip_orders_by_active_sequence_then_counters() {
    let earlier = Tip::empty().appended(10);
    let later = earlier.appended(10);
    assert!(later > earlier, "a tip must advance monotonically");
    assert_ne!(later, earlier, "a reader compares tips for equality");
    let next_segment = Tip {
        sequence: 1,
        frames: 0,
        rows: 0,
    };
    assert!(
        next_segment > later,
        "sequence orders tips across closed segments"
    );
}
