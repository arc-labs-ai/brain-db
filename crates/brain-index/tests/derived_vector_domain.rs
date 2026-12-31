use brain_core::{EntityId, MemoryId, Slot, StatementId};
use brain_index::hype_hnsw::HypeQuestionId;
use brain_index::{
    hype_default_params, statement_question_default_params, EntityHnswError, EntityHnswIndex,
    EntityHnswParams, HypeHnswIndex, StatementHnswError, StatementHnswIndex, StatementHnswParams,
    StatementQuestionHnswIndex, VECTOR_DIM,
};

type Vector = [f32; VECTOR_DIM];

fn unit_vector() -> Vector {
    let mut vector = [0.0; VECTOR_DIM];
    vector[0] = 0.6;
    vector[1] = 0.8;
    vector
}

/// The vectors with no direction: zero, or holding a non-finite lane. Every
/// other f32 vector has one, because its squared norm is summed in f64: the
/// smallest non-zero square, of the least subnormal 2^-149, is 2^-298, above
/// f64's least normal 2^-1022, and the largest sum, VECTOR_DIM * (2^128)^2,
/// is far below f64::MAX near 2^1024.
fn directionless_vectors() -> [(&'static str, Vector); 3] {
    let unit = unit_vector();
    let mut nan = unit;
    nan[2] = f32::NAN;
    let mut infinite = unit;
    infinite[2] = f32::INFINITY;
    [
        ("zero", [0.0; VECTOR_DIM]),
        ("NaN", nan),
        ("infinite", infinite),
    ]
}

/// Two scalings of the unit vector whose every lane squares to zero in f32
/// (each square is below half the least subnormal, 2^-150), so a norm
/// computed in f32 would be zero; each still has the unit vector's
/// direction. The first is stored, the second queried.
fn vectors_whose_f32_squares_underflow() -> [Vector; 2] {
    let unit = unit_vector();
    let vectors = [1e-24_f32, 1e-25].map(|scale| unit.map(|lane| lane * scale));
    for vector in &vectors {
        assert!(vector.iter().all(|&lane| lane * lane == 0.0));
        assert!(vector.iter().any(|&lane| lane != 0.0));
    }
    vectors
}

#[test]
fn entity_vector_domain() {
    let mut index = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
    let id = EntityId::new();
    let unit = unit_vector();
    for (label, vector) in directionless_vectors() {
        index.insert(id, &vector).unwrap();
        assert_eq!(index.len(), 0, "{label} insert added a point");
    }

    let [tiny, tiny_query] = vectors_whose_f32_squares_underflow();
    index.insert(id, &tiny).unwrap();
    assert_eq!(index.search(&unit, 1).unwrap(), vec![(id, 1.0)]);
    assert_eq!(index.search(&tiny_query, 1).unwrap(), vec![(id, 1.0)]);
    for (label, vector) in directionless_vectors() {
        assert!(
            index.search(&vector, 1).unwrap().is_empty(),
            "{label} query matched"
        );
    }

    let duplicate_id = EntityId::new();
    index.insert(duplicate_id, &unit).unwrap();
    assert!(matches!(
        index.insert(duplicate_id, &[0.0; VECTOR_DIM]),
        Err(EntityHnswError::DuplicateEntity(duplicate)) if duplicate == duplicate_id
    ));
    assert!(index.contains(duplicate_id));

    let rejected = directionless_vectors().map(|(label, vector)| (label, EntityId::new(), vector));
    let points = rejected
        .iter()
        .map(|&(_, rejected_id, vector)| (rejected_id, vector));
    let report = index.rebuild(points.chain([(id, unit)])).unwrap();
    assert_eq!(report.inserted, 1);
    assert_eq!(index.len(), 1);
    let k = rejected.len() + 1;
    for (label, rejected_id, vector) in rejected {
        assert!(
            !index.contains(rejected_id),
            "{label} point survived rebuild"
        );
        assert!(
            index.search(&vector, k).unwrap().is_empty(),
            "{label} query matched after rebuild"
        );
    }
    assert_eq!(index.search(&unit, k).unwrap(), vec![(id, 1.0)]);
}

#[test]
fn statement_vector_domain() {
    let mut index = StatementHnswIndex::new(StatementHnswParams::default()).unwrap();
    let id = StatementId::new();
    let unit = unit_vector();
    for (label, vector) in directionless_vectors() {
        index.insert(id, &vector).unwrap();
        assert_eq!(index.len(), 0, "{label} insert added a point");
    }

    let [tiny, tiny_query] = vectors_whose_f32_squares_underflow();
    index.insert(id, &tiny).unwrap();
    assert_eq!(index.search(&unit, 1).unwrap(), vec![(id, 1.0)]);
    assert_eq!(index.search(&tiny_query, 1).unwrap(), vec![(id, 1.0)]);
    for (label, vector) in directionless_vectors() {
        assert!(
            index.search(&vector, 1).unwrap().is_empty(),
            "{label} query matched"
        );
    }

    let duplicate_id = StatementId::new();
    index.insert(duplicate_id, &unit).unwrap();
    assert!(matches!(
        index.insert(duplicate_id, &[0.0; VECTOR_DIM]),
        Err(StatementHnswError::DuplicateStatement(duplicate)) if duplicate == duplicate_id
    ));
    assert!(index.contains(duplicate_id));

    let rejected =
        directionless_vectors().map(|(label, vector)| (label, StatementId::new(), vector));
    let points = rejected
        .iter()
        .map(|&(_, rejected_id, vector)| (rejected_id, vector));
    let report = index.rebuild(points.chain([(id, unit)])).unwrap();
    assert_eq!(report.inserted, 1);
    assert_eq!(index.len(), 1);
    let k = rejected.len() + 1;
    for (label, rejected_id, vector) in rejected {
        assert!(
            !index.contains(rejected_id),
            "{label} point survived rebuild"
        );
        assert!(
            index.search(&vector, k).unwrap().is_empty(),
            "{label} query matched after rebuild"
        );
    }
    assert_eq!(index.search(&unit, k).unwrap(), vec![(id, 1.0)]);
}

#[test]
fn statement_question_vector_domain() {
    let mut index = StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap();
    let id = StatementId::new();
    let unit = unit_vector();
    for (label, vector) in directionless_vectors() {
        index.insert(id, Slot::Object, &vector);
        assert_eq!(index.len(), 0, "{label} insert added a point");
    }

    let [tiny, tiny_query] = vectors_whose_f32_squares_underflow();
    index.insert(id, Slot::Object, &tiny);
    assert_eq!(
        index.search(&unit, 1).unwrap(),
        vec![(id, Slot::Object, 1.0)]
    );
    assert_eq!(
        index.search(&tiny_query, 1).unwrap(),
        vec![(id, Slot::Object, 1.0)]
    );
    for (label, vector) in directionless_vectors() {
        assert!(
            index.search(&vector, 1).unwrap().is_empty(),
            "{label} query matched"
        );
    }

    let rejected =
        directionless_vectors().map(|(label, vector)| (label, StatementId::new(), vector));
    let points = rejected
        .iter()
        .map(|&(_, rejected_id, vector)| (rejected_id, Slot::Object, vector));
    let report = index.rebuild(points.chain([(id, Slot::Object, unit)]));
    assert_eq!(report.inserted, 1);
    assert_eq!(index.len(), 1);
    assert_eq!(report.statements, 1);
    let k = rejected.len() + 1;
    for (label, rejected_id, vector) in rejected {
        assert!(
            !index.contains_statement(rejected_id),
            "{label} point survived rebuild"
        );
        assert!(
            index.search(&vector, k).unwrap().is_empty(),
            "{label} query matched after rebuild"
        );
    }
    assert_eq!(
        index.search(&unit, k).unwrap(),
        vec![(id, Slot::Object, 1.0)]
    );
}

#[test]
fn hype_vector_domain() {
    let mut index = HypeHnswIndex::new(hype_default_params()).unwrap();
    let id = HypeQuestionId::new(MemoryId::pack(1, 1, 1), 1, 0);
    let unit = unit_vector();
    for (label, vector) in directionless_vectors() {
        index.insert(id, &vector);
        assert_eq!(index.len(), 0, "{label} insert added a point");
    }

    let [tiny, tiny_query] = vectors_whose_f32_squares_underflow();
    index.insert(id, &tiny);
    assert_eq!(
        index.search(&unit, 1, |_| Some(1)).unwrap(),
        vec![(id, 1.0)]
    );
    assert_eq!(
        index.search(&tiny_query, 1, |_| Some(1)).unwrap(),
        vec![(id, 1.0)]
    );
    for (label, vector) in directionless_vectors() {
        assert!(
            index.search(&vector, 1, |_| Some(1)).unwrap().is_empty(),
            "{label} query matched"
        );
    }

    index.insert(id, &unit);
    index.insert(id, &[0.0; VECTOR_DIM]);
    assert!(index.search(&unit, 1, |_| Some(1)).unwrap().is_empty());
    assert!(!index.contains_memory(id.memory_id()));
    assert_eq!(index.len(), 2, "zero replacement added a point");

    let mut slots = 2..;
    let rejected = directionless_vectors().map(|(label, vector)| {
        let slot = slots.next().unwrap();
        (
            label,
            HypeQuestionId::new(MemoryId::pack(1, slot, 1), 1, 0),
            vector,
        )
    });
    let points = rejected
        .iter()
        .map(|&(_, rejected_id, vector)| (rejected_id, vector));
    let report = index.rebuild(points.chain([(id, unit)]));
    assert_eq!(report.inserted, 1);
    assert_eq!(index.len(), 1);
    assert_eq!(report.memories, 1);
    let k = rejected.len() + 1;
    for (label, rejected_id, vector) in rejected {
        assert!(
            !index.contains_memory(rejected_id.memory_id()),
            "{label} point survived rebuild"
        );
        assert!(
            index.search(&vector, k, |_| Some(1)).unwrap().is_empty(),
            "{label} query matched after rebuild"
        );
    }
    assert_eq!(
        index.search(&unit, k, |_| Some(1)).unwrap(),
        vec![(id, 1.0)]
    );
}
