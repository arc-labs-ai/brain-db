//! A vector has a searchable direction exactly when it is finite and not
//! zero, whatever the scale of its lanes: lanes whose squares overflow or
//! underflow f32 still have a direction, and that direction is the same as
//! the direction of the same vector at an ordinary scale.

use brain_index::flat::UnitDirection;
use brain_index::params::VECTOR_DIM;

fn scaled(scale: f32) -> [f32; VECTOR_DIM] {
    std::array::from_fn(|lane| scale * ((lane % 7) as f32 - 3.0))
}

fn unit_length(direction: &UnitDirection) -> f64 {
    direction
        .as_slice()
        .iter()
        .map(|&lane| f64::from(lane).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn assert_same_direction(a: &UnitDirection, b: &UnitDirection) {
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() <= 1e-6, "{x} vs {y}");
    }
}

#[test]
fn lanes_whose_squares_overflow_f32_keep_their_direction() {
    let ordinary = UnitDirection::new(&scaled(1.0)).expect("ordinary scale");
    for scale in [1e20_f32, 1e30, f32::MAX / 3.0] {
        let large = UnitDirection::new(&scaled(scale)).expect("a finite vector has a direction");
        assert!((unit_length(&large) - 1.0).abs() < 1e-5, "scale {scale}");
        assert_same_direction(&large, &ordinary);
        assert!((large.cosine(&ordinary) - 1.0).abs() < 1e-5);
    }
    let all_max = UnitDirection::new(&[f32::MAX; VECTOR_DIM]).expect("f32::MAX lanes");
    let expected = (1.0 / (VECTOR_DIM as f64).sqrt()) as f32;
    assert!(all_max
        .as_slice()
        .iter()
        .all(|&lane| (lane - expected).abs() < 1e-6));
}

#[test]
fn lanes_whose_squares_underflow_f32_keep_their_direction() {
    let ordinary = UnitDirection::new(&scaled(1.0)).expect("ordinary scale");
    for scale in [1e-20_f32, 1e-30, f32::MIN_POSITIVE] {
        let small = UnitDirection::new(&scaled(scale)).expect("a non-zero vector has a direction");
        assert!((unit_length(&small) - 1.0).abs() < 1e-5, "scale {scale}");
        assert_same_direction(&small, &ordinary);
    }
    let mut one_subnormal = [0.0_f32; VECTOR_DIM];
    one_subnormal[5] = -f32::from_bits(1);
    let direction = UnitDirection::new(&one_subnormal).expect("the smallest subnormal lane");
    assert_eq!(direction.as_slice()[5], -1.0);
    assert!(direction
        .as_slice()
        .iter()
        .enumerate()
        .all(|(i, &lane)| i == 5 || lane == 0.0));
}

#[test]
fn zero_and_non_finite_vectors_have_no_direction() {
    assert!(UnitDirection::new(&[0.0; VECTOR_DIM]).is_none());
    assert!(UnitDirection::new(&[-0.0; VECTOR_DIM]).is_none());
    for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut vector = scaled(1.0);
        vector[9] = poison;
        assert!(UnitDirection::new(&vector).is_none(), "{poison}");
    }
    assert!(brain_index::cosine(&scaled(1e30), &[0.0; VECTOR_DIM]).is_none());
    let cosine = brain_index::cosine(&scaled(1e30), &scaled(1e-30)).expect("both have directions");
    assert!((cosine - 1.0).abs() < 1e-5);
}
